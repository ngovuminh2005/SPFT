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

Model truyền qua dòng lệnh, các tham số còn lại chỉnh ở đầu file `tbft/sweep_math.sh`:

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `GPUS` | `0,1,2,3` | **Cần sửa theo server.** Các GPU dùng để train và eval |
| `TOKENS_PER_FORWARD` | `16384` | Giảm (ví dụ `8192`) nếu hết bộ nhớ GPU, không đổi kết quả |
| `KEEP_CKPT` | `1` | `0`: xóa checkpoint sau khi eval để đỡ tốn ổ đĩa |
| `WANDB_PROJECT` | `sft_icml` | Tên project wandb, để trống nếu không dùng |
| `LRS` | `5e-5 3e-5` | Learning rate |
| `BETAS` | `0.1 0.07 0.15` | Độ bám model gốc: `beta` lớn thì bám chặt hơn, nhỏ thì học tự do hơn |
| `ALPHAS` | `1` | Dạng hàm loss: `alpha` lớn thì tăng trọng số cho token lệch xa model gốc |
| `EPS_LOWS` | `0.2` | Ngưỡng ngừng học token đã vượt model gốc: lớn thì học lâu hơn |
| `EPS_HIGHS` | `9` | Ngưỡng bỏ qua token tụt quá xa model gốc: lớn thì ít bỏ qua hơn |

Bộ tốt nhất đã tune trên Qwen2.5-Math-1.5B là `lr = 5e-5, beta = 0.1` (được chạy đầu tiên), các giá trị còn lại quét xung quanh nó.
Script chạy mọi tổ hợp: mặc định 2 lr x 3 beta = 6 run cho mỗi model. Muốn tune thêm hoặc bớt thì sửa các danh sách này.

Chạy lần lượt từng model:

```bash
bash sweep_math.sh Qwen/Qwen2.5-Math-7B
bash sweep_math.sh Qwen/Qwen3-8B-Base
bash sweep_math.sh deepseek-ai/deepseek-math-7b-base
```

> Nếu bị dừng giữa chừng, chạy lại đúng lệnh trên, các run đã xong sẽ được bỏ qua.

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
