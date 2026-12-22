# Chạy sweep TBFT trên bộ dữ liệu toán (NuminaMath-CoT 100k)

README này mô tả nhanh cách cài môi trường, chuẩn bị dataset và chạy sweep. Mỗi run train 1 epoch rồi tự eval ở `t = 0.3`.

## 1. Cài đặt môi trường

Chạy các lệnh sau từ thư mục gốc của project (các bước sau cũng chạy trong `tbft/`):

```bash
cd tbft

conda create --prefix ./env python=3.10 -y
conda activate ./env

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

wandb login
```

wandb đã bật sẵn (project `sft_icml`). Thay cho `wandb login`, có thể để API key trong file `wandb_key.txt` ở thư mục gốc.

## 2. Chuẩn bị dataset

```bash
bash prepare_data.sh
```

## 3. Chạy sweep

Sửa các biến ở đầu file `tbft/sweep_math.sh` (`GPUS`, `MODELS`, `METHODS`, `BETAS`, `ALPHAS`, `EPS_LOWS`, `EPS_HIGHS`), rồi chạy:

```bash
bash sweep_math.sh
```

> Nếu bị dừng giữa chừng, chạy lại đúng lệnh trên, các run đã xong sẽ được bỏ qua. Nếu hết bộ nhớ GPU, giảm `TOKENS_PER_FORWARD`.

## 4. Kết quả

```bash
python results.py outputs/math
```

Kết quả của mỗi run nằm trong:

```text
tbft/outputs/math/<model>/<run>/
```

Mỗi thư mục chứa checkpoint (khoảng 16 GB), log và điểm eval (`eval_t0.3/summary.json`).
