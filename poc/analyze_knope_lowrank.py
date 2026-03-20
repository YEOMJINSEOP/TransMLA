"""
k_nope low-rank structure 분석 스크립트.

TransMLA의 partial_rope 변환 후:
  - k_rope (앞 qk_mqa_dim=64 차원): 가장 중요한 주파수 성분, RoPE 적용
  - k_nope (나머지 448 차원): 위치 무관, LoraQKV에서 저랭크 압축 대상

이 스크립트는 k_nope가 실제로 low-rank인지 cumulative energy 분석으로 검증한다.
비교 대상: (1) 원본 모델의 Pre-RoPE Key (2) partial_rope 후 k_nope

Usage:
    python scripts/analyze_knope_lowrank.py \
        --model-path Qwen/Qwen2.5-7B-Instruct \
        --freqfold 4 \
        --cal-nsamples 128 \
        --cal-batch-size 8
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'transmla'))

import torch
import argparse
import matplotlib.pyplot as plt
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from utils import get_dataset, prepare_dataloader, get_qkv_calibrate_outputs
from partial_rope import partial_rope


def perform_pca(X: torch.Tensor, device="cpu"):
    """X^T X의 eigendecomposition. (eigenvalues, eigenvectors) 내림차순 반환."""
    X = X.double().to(device)
    G = X.t() @ X
    vals, vecs = torch.linalg.eigh(G)
    idx = torch.argsort(vals, descending=True)
    return vals[idx].float().cpu(), vecs[:, idx].float().cpu()


def calc_cumulative_energy(vals: torch.Tensor) -> torch.Tensor:
    v = vals.clamp_min(0)
    return torch.cumsum(v / v.sum(), dim=0)


def collect_flat(qkv_outputs, key, layer_idx):
    """hook으로 수집된 outputs를 (N, dim) 형태로 flatten."""
    batches = qkv_outputs[key][layer_idx]
    return torch.cat([b.reshape(-1, b.shape[-1]) for b in batches], dim=0).float()


def main():
    parser = argparse.ArgumentParser(description="Analyze k_nope low-rank structure")
    parser.add_argument("--model-path", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--freqfold", type=int, default=4)
    parser.add_argument("--qk-mqa-dim", type=int, default=64)
    parser.add_argument("--cal-dataset", type=str, default="wikitext2")
    parser.add_argument("--cal-nsamples", type=int, default=128)
    parser.add_argument("--cal-batch-size", type=int, default=8)
    parser.add_argument("--cal-max-seqlen", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", type=str, default="bf16", choices=["fp16", "bf16"])
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-dir", type=str, default="figures/knope_analysis")
    parser.add_argument("--layers", type=str, default=None,
                        help="개별 플롯할 레이어 (e.g., '0,7,14,21,27'). 미지정시 자동 선택.")
    args = parser.parse_args()

    print(f"Model: {args.model_path}")
    print(f"freqfold={args.freqfold}, qk_mqa_dim={args.qk_mqa_dim}")

    # ======================================================================
    # 1. Load model & tokenizer
    # ======================================================================
    torch_dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch_dtype, device_map=args.device,
        _attn_implementation="sdpa", trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    head_dim = getattr(model.config, 'head_dim', None) or (
        model.config.hidden_size // model.config.num_attention_heads
    )
    model.config.head_dim = head_dim
    collapse = head_dim // args.qk_mqa_dim
    num_layers = len(model.model.layers)
    num_kv_heads = model.config.num_key_value_heads
    latent_dim = num_kv_heads * head_dim
    nope_dim = latent_dim - args.qk_mqa_dim

    print(f"head_dim={head_dim}, collapse={collapse}, num_layers={num_layers}")
    print(f"num_kv_heads={num_kv_heads}, latent_dim={latent_dim}, nope_dim={nope_dim}")

    # ======================================================================
    # 2. Calibration data
    # ======================================================================
    dataset = get_dataset(args.cal_dataset)
    train_loader = prepare_dataloader(
        dataset["train"], tokenizer,
        max_seqlen=args.cal_max_seqlen, batch_size=args.cal_batch_size,
        nsamples=args.cal_nsamples, seed=args.seed,
    )

    # ======================================================================
    # 3. Partial RoPE 적용
    # ======================================================================
    print("\n" + "=" * 60)
    print("  [Phase 1] Applying Partial RoPE transformation")
    print("=" * 60)
    model = partial_rope(
        model, tokenizer, train_loader, None,
        freqfold=args.freqfold, collapse=collapse,
    )

    # ======================================================================
    # 5. [Target] 변환 후 모델의 rotated key 수집
    # ======================================================================
    print("\n" + "=" * 60)
    print("  [Phase 2] Post-partial-rope: rotated Key calibration")
    print("=" * 60)
    post_qkv = get_qkv_calibrate_outputs(model, train_loader, "Collecting rotated keys")

    # ======================================================================
    # 6. Per-layer PCA 분석
    # ======================================================================
    print("\n" + "=" * 60)
    print(f"  [Phase 3] PCA Analysis  (nope_dim={nope_dim}, rope_dim={args.qk_mqa_dim})")
    print("=" * 60)

    pca_device = "cuda" if torch.cuda.is_available() else "cpu"
    energy_targets = [0.80, 0.90, 0.95, 0.99]

    # 결과 저장
    nope_cum_energies = []
    rope_cum_energies = []
    value_cum_energies = []
    joint_cum_energies = []
    nope_ranks = []
    rope_ranks = []
    value_ranks = []
    joint_ranks = []
    joint_dim = nope_dim + latent_dim  # k_nope + v

    print(f"\n{'Layer':>5} | {'k_nope('+str(nope_dim)+')':>14} | {'k_rope('+str(args.qk_mqa_dim)+')':>10} | {'value('+str(latent_dim)+')':>12} | {'joint('+str(joint_dim)+')':>12}  (R@90%)")
    print("-" * 100)

    for layer_idx in range(num_layers):
        post_k = collect_flat(post_qkv, "key", layer_idx)      # (N, latent_dim)
        post_v = collect_flat(post_qkv, "value", layer_idx)    # (N, latent_dim)
        post_k_rope = post_k[:, :args.qk_mqa_dim]              # (N, 64)
        post_k_nope = post_k[:, args.qk_mqa_dim:]              # (N, 960)

        # balance k_nope norm to match v norm (same as lora_qkv.py balance_kv_ratio=1)
        k_nope_norm = post_k_nope.norm(p=2, dim=0).mean()
        v_norm = post_v.norm(p=2, dim=0).mean()
        ratio = k_nope_norm / v_norm
        balanced_k_nope = post_k_nope / ratio

        # joint kv_nope = [balanced_k_nope | v]
        joint_kv_nope = torch.cat([balanced_k_nope, post_v], dim=-1)  # (N, nope_dim + latent_dim)

        # k_nope PCA
        nope_vals, _ = perform_pca(post_k_nope, device=pca_device)
        nope_ce = calc_cumulative_energy(nope_vals)
        nope_cum_energies.append(nope_ce)

        n_ranks = {}
        for t in energy_targets:
            n_ranks[t] = torch.searchsorted(nope_ce, t).item() + 1
        nope_ranks.append(n_ranks)

        # k_rope PCA
        rope_vals, _ = perform_pca(post_k_rope, device=pca_device)
        rope_ce = calc_cumulative_energy(rope_vals)
        rope_cum_energies.append(rope_ce)

        r_ranks = {}
        for t in energy_targets:
            r_ranks[t] = torch.searchsorted(rope_ce, t).item() + 1
        rope_ranks.append(r_ranks)

        # value PCA
        v_vals, _ = perform_pca(post_v, device=pca_device)
        v_ce = calc_cumulative_energy(v_vals)
        value_cum_energies.append(v_ce)

        v_ranks = {}
        for t in energy_targets:
            v_ranks[t] = torch.searchsorted(v_ce, t).item() + 1
        value_ranks.append(v_ranks)

        # joint kv_nope PCA
        joint_vals, _ = perform_pca(joint_kv_nope, device=pca_device)
        joint_ce = calc_cumulative_energy(joint_vals)
        joint_cum_energies.append(joint_ce)

        j_ranks = {}
        for t in energy_targets:
            j_ranks[t] = torch.searchsorted(joint_ce, t).item() + 1
        joint_ranks.append(j_ranks)

        print(f"{layer_idx:>5} | R={n_ranks[0.90]:>4}/{nope_dim}      | R={r_ranks[0.90]:>4}/{args.qk_mqa_dim} | R={v_ranks[0.90]:>4}/{latent_dim}  | R={j_ranks[0.90]:>4}/{joint_dim}")

    # ======================================================================
    # 7. Visualization (3 plots)
    # ======================================================================
    os.makedirs(args.output_dir, exist_ok=True)

    if args.layers:
        selected_layers = [int(x) for x in args.layers.split(",")]
    else:
        selected_layers = sorted(set([
            0, num_layers // 4, num_layers // 2, 3 * num_layers // 4, num_layers - 1
        ]))

    cmap = plt.cm.viridis(np.linspace(0, 1, len(selected_layers)))

    def plot_cumulative_energy(ax, cum_energies, ranks_list, selected_layers, cmap, title, total_dim):
        """cumulative energy 곡선 + 90%/95% 수직선 표시."""
        for i, layer_idx in enumerate(selected_layers):
            ce = cum_energies[layer_idx].numpy()
            ax.plot(ce, linewidth=2, color=cmap[i], label=f'Layer {layer_idx}')

        for t, ls, color in [(0.90, '--', '#E53935'), (0.95, ':', '#1E88E5')]:
            ax.axhline(y=t, color='gray', linestyle=':', alpha=0.4)
            avg_rank = int(np.mean([ranks_list[l][t] for l in range(num_layers)]))
            ax.axvline(x=avg_rank, color=color, linestyle=ls, linewidth=1.5, alpha=0.8)
            pct = avg_rank / total_dim * 100
            # 텍스트를 axes 좌표계로 배치 (y=0.05 = 차트 하단 근처)
            ax.text(avg_rank + total_dim * 0.01, 0.05, f'{int(t*100)}% avg R={avg_rank} ({pct:.1f}%)',
                    color=color, fontsize=10, fontweight='bold', rotation=90, va='bottom',
                    transform=ax.get_xaxis_transform())

        ax.set_title(title)
        ax.set_xlabel('Rank Index')
        ax.set_ylabel('Cumulative Explained Energy Ratio')
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)

    # ------------------------------------------------------------------
    # Plot 1: k_nope cumulative energy
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_cumulative_energy(ax, nope_cum_energies, nope_ranks, selected_layers, cmap,
                           f'k_nope Cumulative Energy ({nope_dim}d, freqfold={args.freqfold})', nope_dim)
    fig.tight_layout()
    path1 = os.path.join(args.output_dir, "knope_cumulative_energy.png")
    fig.savefig(path1, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\nSaved: {path1}")

    # ------------------------------------------------------------------
    # Plot 2: k_rope cumulative energy
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_cumulative_energy(ax, rope_cum_energies, rope_ranks, selected_layers, cmap,
                           f'k_rope Cumulative Energy ({args.qk_mqa_dim}d, freqfold={args.freqfold})', args.qk_mqa_dim)
    fig.tight_layout()
    path2 = os.path.join(args.output_dir, "krope_cumulative_energy.png")
    fig.savefig(path2, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path2}")

    # ------------------------------------------------------------------
    # Plot 3: value cumulative energy
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_cumulative_energy(ax, value_cum_energies, value_ranks, selected_layers, cmap,
                           f'Value Cumulative Energy ({latent_dim}d, freqfold={args.freqfold})', latent_dim)
    fig.tight_layout()
    path3 = os.path.join(args.output_dir, "value_cumulative_energy.png")
    fig.savefig(path3, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path3}")

    # ------------------------------------------------------------------
    # Plot 4: joint kv_nope cumulative energy
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_cumulative_energy(ax, joint_cum_energies, joint_ranks, selected_layers, cmap,
                           f'Joint [k_nope | v] Cumulative Energy ({joint_dim}d, freqfold={args.freqfold})', joint_dim)
    fig.tight_layout()
    path4 = os.path.join(args.output_dir, "joint_kv_nope_cumulative_energy.png")
    fig.savefig(path4, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path4}")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    avg_nope_r90 = np.mean([nope_ranks[l][0.90] for l in range(num_layers)])
    avg_rope_r90 = np.mean([rope_ranks[l][0.90] for l in range(num_layers)])
    avg_value_r90 = np.mean([value_ranks[l][0.90] for l in range(num_layers)])
    avg_joint_r90 = np.mean([joint_ranks[l][0.90] for l in range(num_layers)])
    print(f"\n{'='*60}")
    print(f"  Summary")
    print(f"{'='*60}")
    print(f"  k_nope ({nope_dim}d)       Avg R@90%: {avg_nope_r90:.1f}  ({avg_nope_r90/nope_dim*100:.1f}%)")
    print(f"  k_rope ({args.qk_mqa_dim}d)        Avg R@90%: {avg_rope_r90:.1f}  ({avg_rope_r90/args.qk_mqa_dim*100:.1f}%)")
    print(f"  value ({latent_dim}d)       Avg R@90%: {avg_value_r90:.1f}  ({avg_value_r90/latent_dim*100:.1f}%)")
    print(f"  joint [k_nope|v] ({joint_dim}d) Avg R@90%: {avg_joint_r90:.1f}  ({avg_joint_r90/joint_dim*100:.1f}%)")


if __name__ == "__main__":
    main()
