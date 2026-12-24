# Hướng Dẫn Đánh Giá Checkpoint Baseline & Đẩy Kết Quả Lên W&B

Tài liệu này hướng dẫn cách chạy script đánh giá độc lập cho các checkpoint baseline đã huấn luyện sẵn (`sft`, `dft`, `eaft`, `idft`, `talr`, `asft`, `prift_prob`, `prift_mass`, `spft`, `pft`, `base`, hoặc `tbft`) và tự động đẩy điểm lên **Weights & Biases** mà không cần huấn luyện lại.

---

## 1. Thành phần

- `tbft/eval_baselines.py`: Script Python điều phối tự động quét checkpoint, gọi đúng bộ đánh giá (`math`, `code`, hoặc `medical`) song song dữ liệu qua vLLM và đẩy kết quả lên W&B.
- `tbft/eval_baselines.sh`: Wrapper bash dùng nhanh trên server (chỉnh cấu hình bằng biến môi trường, cùng phong cách với `sweep_*.sh`).
- `tbft/tests/test_eval_baselines.py`: Kiểm thử đơn vị trên CPU cho logic quét checkpoint, chọn prompt và định dạng metric W&B.

### Các định dạng thư mục checkpoint được hỗ trợ tự động

Script tự nhận diện cả 3 cấu trúc lưu checkpoint phổ biến (tự bỏ qua các thư mục chưa lưu xong như `ckpt.partial`):

1. `<run_dir>/ckpt/` (định dạng chuẩn của `tbft/src/train.py`).
2. `<run_dir>/global_step_*/` (tự động chọn step cao nhất có đủ `config.json` và trọng số).
3. Thư mục Hugging Face trực tiếp chứa `config.json` và `model*.safetensors` hoặc `pytorch_model*.bin`.

### Checkpoint train bằng nhiều GPU

`src/train.py` bản cũ ghi tên class của FSDP2 vào `config.json` (`FSDPQwen2ForCausalLM`) khi train từ 2 GPU trở lên, nên vLLM báo `Cannot find model module`. `eval/vllm_dp.py` giờ tự dùng đúng tên khi load, **không cần train lại và không sửa checkpoint**. Các script `sweep_*.sh` cũng được sửa theo: chạy lại đúng lệnh cũ, checkpoint đã có sẽ chỉ được eval.

---

## 2. Chuẩn bị trước khi chạy trên server

```bash
cd tbft
conda activate ./env   # hoặc kích hoạt môi trường Python đã cài requirements.txt
```

### Cấu hình Weights & Biases

Chọn **1 trong 3** cách (script tự nhận):

1. Đặt API key vào tệp `wandb_key.txt` tại thư mục gốc repository (khuyên dùng trên server không tương tác).
2. Chạy `wandb login` một lần trên server.
3. Xuất biến môi trường `export WANDB_API_KEY=<key>` trước khi chạy.

> Nếu server không có mạng hoặc chưa đăng nhập W&B, script tự động chuyển sang `mode="offline"` (không làm mất điểm đánh giá); sau đó có thể đồng bộ bằng `wandb sync`.

---

## 3. Các lệnh chạy thường dùng

Mọi lệnh bên dưới chạy từ thư mục `tbft/`.

### Bước 1 — Xem trước danh sách checkpoint (khuyên chạy trước, không dùng GPU)

```bash
ROOTS="outputs/math" bash eval_baselines.sh --dry-run
```

### Bước 2 — Chạy đánh giá & tự động đẩy lên W&B

#### A. Đánh giá Math (5 bộ: MATH-500, Minerva, OlympiadBench, AIME24, AMC23)

Mặc định `TASK=math`, `TEMPERATURES="1.0"`, `N_SAMPLES=16`, `BASELINES_ONLY=1` (bỏ qua `tbft`), `WANDB_PROJECT=sft_icml`:

```bash
# Đánh giá toàn bộ checkpoint baseline nằm dưới outputs/math trên 4 GPU
GPUS=0,1,2,3 WANDB_PROJECT=sft_icml bash eval_baselines.sh

# Quét nhiều thư mục checkpoint cùng lúc
GPUS=0,1,2,3 ROOTS="outputs/math/Qwen3-8B-Base outputs/math/Qwen2.5-Math-7B" \
  WANDB_PROJECT=sft_icml bash eval_baselines.sh

# Đánh giá ở cả 2 mức nhiệt độ t = 0.3 và t = 1.0
GPUS=0,1,2,3 TEMPERATURES="0.3 1.0" N_SAMPLES=16 \
  WANDB_PROJECT=sft_icml bash eval_baselines.sh

# Đánh giá đích danh 1 hoặc vài checkpoint cụ thể
GPUS=0,1 WANDB_PROJECT=sft_icml bash eval_baselines.sh \
  --ckpts outputs/math/deepseek-math-7b-instruct/sft_lr5e-5_s2 \
          outputs/math/deepseek-math-7b-instruct/dft_lr5e-5_s2
```

> Prompt tự động nhận diện: nếu đường dẫn hoặc `args.json` chứa `deepseek` thì dùng `deepseek-math`, `chat` hoặc Qwen thì dùng `qwen-boxed`. Model khác (ví dụ Llama) sẽ báo lỗi thay vì đoán prompt; các checkpoint còn lại vẫn chạy tiếp. Có thể ép thủ công bằng `--prompt qwen-boxed` hoặc `--prompt deepseek-math`.

#### B. Đánh giá Code (HumanEval+, MBPP+, LiveCodeBench v5/v6)

Yêu cầu đã chuẩn bị `data/lcb` (`test5.jsonl`, `test6.jsonl`) qua `bash prepare_data_code_medical.sh`. Mặc định `TEMPERATURES="0.3"`, `N_SAMPLES=10`:

```bash
GPUS=0,1,2,3 TASK=code ROOTS="outputs/code" WANDB_PROJECT=sft_icml bash eval_baselines.sh
```

#### C. Đánh giá Medical (11 bộ trắc nghiệm y khoa)

Yêu cầu đã có `data/medical_eval.json`. Mặc định `TEMPERATURES="0.3"`, `N_SAMPLES=1` (tự chọn `alpaca` cho LLaMA-2 và `chat` cho các model còn lại; có thể ép bằng `--prompt-format`):

```bash
GPUS=0,1,2,3 TASK=medical ROOTS="outputs/medical" WANDB_PROJECT=sft_icml bash eval_baselines.sh
```

---

## 4. Các tùy chọn mở rộng hữu ích

| Tùy chọn / Biến môi trường | Ý nghĩa |
|---|---|
| `GPUS=0,1,2,3` | Danh sách GPU dùng cho vLLM data-parallel |
| `WANDB_PROJECT=sft_icml` | Tên project W&B (đặt rỗng `WANDB_PROJECT=""` để tắt W&B) |
| `BASELINES_ONLY=0` | Đánh giá **tất cả** checkpoint tìm được (bao gồm cả `tbft`) |
| `--methods sft dft prift_mass` | Chỉ đánh giá các phương pháp được liệt kê |
| `--include "Qwen3"` / `--exclude "s0"` | Lọc tên run theo biểu thức chính quy |
| `--eval-root <dir>` | Lưu kết quả `eval_t*/` sang thư mục riêng thay vì ghi vào thư mục checkpoint |
| `--limit 20` | Smoke test nhanh trên `20` bài mỗi tập; lưu riêng ở `smoke20_eval_t<T>/`, không đẩy lên W&B và không bị tính là đã eval xong |
| `--force` | Chạy lại eval dù đã có `eval_t*/summary.json` |
| `--force-wandb` | Đẩy lại lên W&B các `summary.json` đã có sẵn (không chạy lại eval) |
| `--wandb-entity <team>` | Chỉ định team/entity trên W&B nếu cần |

---

## 5. Cách dữ liệu được lưu và hiển thị trên W&B

- Mỗi cặp `(checkpoint, temperature)` lưu đầy đủ câu trả lời, log và bảng điểm tại `<run_dir>/eval_t<T>/summary.json` và `<run_dir>/eval_t<T>.log`.
- Nếu `<run_dir>/wandb_id.txt` đã tồn tại từ lúc huấn luyện, script tự động **gắn điểm đánh giá vào đúng run huấn luyện đó** trên W&B.
- Nếu checkpoint không có `wandb_id.txt`, script tự tạo run mới với tên gọn (`<task>/<model>/<run>`), ghi lại `wandb_id.txt`, nạp `config` từ `args.json` (nếu có) và gắn tag theo `task` + `method`.
- Tên metric trên W&B giữ đồng nhất 100% với `src/wandb_utils.py`:
  - Math: `eval_t1.0/math_oai_avg@16`, `eval_t1.0/math_oai_pass@16`, ..., `eval_t1.0/mean_avg@16`, `eval_t1.0/mean_pass@16`.
  - Code: `eval_t0.3/humaneval`, `eval_t0.3/mbpp`, `eval_t0.3/lcb_v5`, `eval_t0.3/lcb_v6`, `eval_t0.3/mean`.
  - Medical: `eval_t0.3/MedMC`, ..., `eval_t0.3/avg10`, `eval_t0.3/HLE`, `eval_t0.3/avg11`.
- Để tổng hợp bảng Markdown cục bộ sau khi chạy xong:

```bash
python results.py outputs/math
```

---

## 6. Kiểm thử nhanh (không cần GPU)

```bash
python -m pytest -q tests/test_cpu.py tests/test_eval_baselines.py
```
