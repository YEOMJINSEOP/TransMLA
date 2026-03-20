```bash
bash scripts/convert/qwen2.5-7B-Instruct.sh
```

converter.py

------------------------------------------------------------------------------------------------------------

# Stage 1: 원본 모델 로드 및 PPL 평가
(converter.py:52-69)
1. 모델/토크나이저 로드: Qwen/Qwen2.5-7B-Instruct를 bf16, SDPA attention으로 로드
2. 데이터셋 준비: wikitext2의 train(128샘플, seqlen=256)과 test 로더 생성
3. 원본 PPL 측정: test 데이터로 원본 모델의 perplexity 평가 (기준선)

------------------------------------------------------------------------------------------------------------

# Stage 2: Partial RoPE 변환
(converter.py:71-89 → partial_rope.py)

목적: 기존 GQA attention의 Key에서 RoPE(위치 인코딩)를 부분적으로 분리하여, RoPE가 적용되는 차원과 적용되지 않는 차원(nope)으로 나눔


1. Calibration: 원본 모델에 훈련 데이터를 통과시켜 각 레이어의 Q/K/V 출력을 hook으로 수집 (utils.py:316-385)

2. 각 레이어의 self_attn을 PartialRope 모듈로 교체:
    - K/V up-projection 삽입: GQA의 KV 그룹 반복을 명시적 up-projection 행렬로 변환 (partial_rope.py:74-83)
    - Joint Complex PCA: Key 출력에 대해 주파수별 공분산 행렬을 구해 고유벡터 분해 → 주파수 정렬 회전 행렬 Rk 생성 (partial_rope.py:86-106)
    - K projection 회전: Rk를 사용해 k_proj, k_up_proj 가중치를 회전 → 중요한 주파수는 RoPE 적용, 덜 중요한 주파수는 NoPE 영역으로 분리 (partial_rope.py:108-140)

변환 후 forward: Q는 기존 q_proj 후 k_up_proj를 흡수, K/V는 latent 차원으로 압축된 채로 캐싱, RoPE는 collapse된 (축소된) cos/sin에만 적용 (partial_rope.py:142-192)


------------------------------------------------------------------------------------------------------------

# Stage 3: Low-Rank QKV 변환 (MLA화)
(converter.py:93-106 → lora_qkv.py)

목적: Partial RoPE 모델을 DeepSeek-style MLA 구조로 최종 변환 — KV를 저랭크 압축

1. Calibration: Partial RoPE 모델에 대해 다시 Q/K/V 출력 수집
2. 각 레이어의 self_attn을 LoraQKV 모듈로 교체:
    Balance KV: K와 V의 nope 부분 norm 비율을 맞춤 (ratio=1)
    PCA for KV 압축: K(nope)와 V를 concat한 결과에 PCA 적용 → 저랭크 회전 행렬 R_kv 생성 (utils.py:388-403)
    KV 저랭크 분해: kv_a_proj_with_mqa (hidden → kv_lora_rank+qk_mqa_dim) + kv_b_proj (kv_lora_rank → 2×num_heads×head_dim)로 분해
    Q 변환: K의 rope up-projection을 Q에 흡수 → Q가 [q_nope, q_rope]를 동시에 출력


변환 후 forward (lora_qkv.py:220-275): DeepSeek-V3 스타일 MLA attention
    Q: hidden → q_proj → [q_nope | q_rope]
    KV: hidden → kv_a_proj → [compressed_kv | k_rope] → kv_b_proj → [k_nope | v]
    RoPE는 q_rope, k_rope에만 적용 (qk_mqa_dim=64 차원)

------------------------------------------------------------------------------------------------------------

# Stage 4: 저장 및 Config 수정
(converter.py:101-106 → modify_config.py)

모델/토크나이저 저장: outputs/qwen2_5-7B-Instruct-deepseek/에 저장
config.json 수정:
model_type → "deepseek_v3"
auto_map → LlamaMLAConfig/LlamaMLAForCausalLM 커스텀 클래스 매핑
MLA 관련 설정 추가: qk_rope_head_dim=64, kv_lora_rank=512, q_lora_rank=None 등
커스텀 transformers 파일 복사: transmla/transformers/llama/ 및 transmla/transformers/mla.py를 저장 경로에 복사