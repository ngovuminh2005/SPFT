# Chạy sweep TBFT trên bộ dữ liệu toán (NuminaMath-CoT 100k)

README này mô tả nhanh cách cài môi trường, chuẩn bị dataset và chạy sweep. Sweep chỉ tune TBFT trên Qwen2.5-Math-7B, Qwen3-8B
và DeepSeekMath-7B. Mỗi run train 1 epoch rồi eval ở `t = 0.3`, log chung vào một run wandb.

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

Các giá trị mặc định là tham số tốt nhất đã tune trên Qwen2.5-Math-1.5B (mỗi model 2 run, ứng với 2 learning rate):

```text
beta = 0.1, alpha = 1, eps_low = 0.2, eps_high = 9, lr = 5e-5 và 3e-5
```

Sửa `GPUS` và lưới (`LRS`, `BETAS`, `ALPHAS`, `EPS_LOWS`, `EPS_HIGHS`) ở đầu file `tbft/sweep_math.sh`, rồi chạy lần lượt từng model:

```bash
bash sweep_math.sh Qwen/Qwen2.5-Math-7B
bash sweep_math.sh Qwen/Qwen3-8B-Base
bash sweep_math.sh deepseek-ai/deepseek-math-7b-base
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

Mỗi thư mục chứa checkpoint (khoảng 16 GB), log và điểm eval (`eval_t0.3/summary.json`). Trên wandb, điểm nằm ở các mục
`eval_t0.3/...` trong cùng run với loss lúc train.
