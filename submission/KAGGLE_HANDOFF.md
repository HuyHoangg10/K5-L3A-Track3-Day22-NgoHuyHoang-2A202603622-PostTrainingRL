# Hướng dẫn chạy phần GPU (27 điểm): Colab trước, Kaggle dự phòng

Phần CPU đã xong và đã push. Tài liệu này là các bước **bạn tự làm** để có run GPU. Mình (Claude Code) chưa chạy gì trên GPU.

**Fork của bạn:** `https://github.com/HuyHoangg10/K5-L3A-Track3-Day22-NgoHuyHoang-2A202603622-PostTrainingRL.git`

## 0. Colab có làm được không? (kết luận)

**Có thể làm trên Colab free, thử Colab trước; hết quota thì sang Kaggle.** Cơ sở:

- Repo có sẵn `notebooks/01_train_colab.ipynb`, chạy được trên **T4** (cùng loại GPU với Kaggle). Số đo trong `GUIDE.md` (T4, Qwen3.5-2B): VRAM đỉnh 5,5 GiB khi train và 7,0 GiB khi sinh, T4 có 15 GiB nên đủ chỗ.
- Tổng thời gian GPU, ước lượng từ bảng đo trong `GUIDE.md` (chưa tự đo): **Pha dev khoảng 50–60 phút** (cài gói 1 phút, smoke 1,5 phút, GRPO 17 phút, DAPO 22 phút, sinh dev cho 3 checkpoint khoảng 8–9 phút). **Pha held-out khoảng 15 phút.** Tổng khoảng 1 giờ 15 phút, chia hai phiên.
- Notebook Colab lưu output vào Google Drive (`MyDrive/t3d22`), nên nếu phiên bị ngắt thì chạy lại từ đầu: profile đã train xong được bỏ qua.

Rủi ro của Colab free (mình không kiểm tra được hạn mức tài khoản của bạn, đây là hiểu biết chung):

- T4 không được đảm bảo; có thể báo hết GPU hoặc ngắt phiên khi dùng nhiều. Colab free cần **giữ tab trình duyệt mở** và có bước đăng nhập Drive (`drive.mount`) nên không chạy nền hoàn toàn được.
- Nếu Colab báo không có GPU, hoặc phiên bị ngắt hai lần liên tiếp → chuyển ngay sang Kaggle (mục 7). Kaggle có hạn mức GPU hàng tuần và có chế độ **Save & Run All** chạy nền, hợp với lượt dài 1 giờ.

## 1. Việc cần có trước khi chạy

- Mọi thứ đã push lên fork (`git status` sạch, `git log -1` trùng `origin/main`). Notebook sẽ clone `main` của fork.
- **Không lưu notebook ngược vào repo** (notebook nằm trong `FROZEN.sha256`, sửa là R8 trượt). Colab: không chọn *Save a copy in GitHub*. Kaggle: không liên kết GitHub.
- Chỉ sửa **một dòng** trong bản notebook trên Colab/Kaggle (không sửa file trong repo): `REPO_URL` thành URL fork ở trên.
- Kaggle cần xác minh số điện thoại (Settings của tài khoản) mới bật được GPU và Internet.

## 2. Pha A (dev): train GRPO, train DAPO, sinh completion dev

**Colab:** mở https://colab.research.google.com → *Upload* tệp `notebooks/01_train_colab.ipynb` từ repo trên laptop → *Runtime → Change runtime type → T4 GPU*.

**Kaggle:** *Create → Notebook → File → Import Notebook* chọn `notebooks/02_train_kaggle.ipynb`. Mở *Settings*: Accelerator = **GPU T4 x2** (không chọn P100), **Internet = On**. Notebook ghim `CUDA_VISIBLE_DEVICES=0` nên chỉ dùng một T4; T4 thứ hai để không.

Ô cấu hình (ô code thứ nhất): đặt

```python
REPO_URL = "https://github.com/HuyHoangg10/K5-L3A-Track3-Day22-NgoHuyHoang-2A202603622-PostTrainingRL.git"
BRANCH = "main"
STAGE = "dev"
```

Chạy hết các ô (Colab: *Runtime → Run all*; Kaggle: *Save Version → Save & Run All (Commit)* để chạy nền). Notebook sẽ: clone fork, `pip install -r requirements-gpu.txt`, `gpu.preflight`, `make-data`, smoke test, train **GRPO 60 bước** và **DAPO 60 bước** (`max_steps=60` đã khóa trong profile), `check-run`, sinh completion cho dev, rồi đóng gói `t3d22-dev.zip`.

Tải về: **`t3d22-dev.zip`** (Colab: `MyDrive/t3d22/t3d22-dev.zip`; Kaggle: tab *Output* của phiên bản đã chạy xong, thư mục `t3d22/`). Zip chứa `results/own/` (log train, rollout, completion dev, manifest) và `adapters/` (adapter LoRA của GRPO và DAPO, mỗi cái khoảng 44 MB, giới hạn 50 MB).

## 3. Trên laptop sau pha A: đưa file vào repo, kiểm tra, lock protocol

Đặt `t3d22-dev.zip` vào thư mục gốc repo, rồi (PowerShell, `PYTHONUTF8=1`):

```powershell
cd D:\learning\vin_uni\K5-L3A-Track3-Day22-NgoHuyHoang-2A202603622-PostTrainingRL
$env:PYTHONUTF8 = "1"
Expand-Archive t3d22-dev.zip -DestinationPath . -Force
Test-Path results\own\manifest.json
Test-Path adapters\grpo
```

Hai lệnh `Test-Path` phải ra `True`. Nếu ra `False`, zip bị giải nén vào thư mục con `t3d22-dev\`: chuyển `results\own` và `adapters` ra gốc repo.

```powershell
python run.py check-run results/own
python run.py trace --source own
python run.py check CP3 --with-own
```

Commit và push (commit này đưa log, adapter, trace vào repo):

```powershell
git add -A
git commit -m "CP3: GPU run and trace"
git push
```

Đánh giá dev rồi **chọn 5 threshold trên dev** (xem `results/dev.json`, sửa `ACCEPTANCE.yaml`; ý nghĩa từng ngưỡng ghi ngay trong tệp):

```powershell
python run.py eval --source own --split dev
```

Điền `ACCEPTANCE.yaml` (`min_delta_pass_at_1`, `min_ci_lower_pass_at_1`, `min_delta_pass_at_4`, `min_format_rate`, `max_family_drop_pass_at_1`), ghi lý do chọn vào `submission/REPORT.md` mục 4, rồi khóa protocol. **Đây là bước không đảo ngược:** sau commit này không được sửa `ACCEPTANCE.yaml`, `rlvr/verifiers.py`, `rlvr/prompting.py`.

```powershell
python run.py lock-protocol --source own
git add -A
git commit -m "CP4: lock protocol"
git push
```

## 4. Pha B (held-out)

Quay lại notebook (Colab/Kaggle). Đổi `STAGE = "heldout"` và chạy lại **từ đầu** notebook. Pha này không train lại: nó kéo commit `CP4: lock protocol` từ fork rồi sinh completion trên held-out. Tải **`t3d22-heldout.zip`**.

Lưu ý Kaggle: phiên mới không còn output cũ, nhưng không sao vì pha B dùng `results/own/` và `adapters/` đã commit trong fork.

## 5. Trên laptop sau pha B

```powershell
Expand-Archive t3d22-heldout.zip -DestinationPath . -Force
python run.py eval --source own --split heldout --protocol results/protocol.json
python run.py check CP4 --with-own
python run.py hacking --source own --check
git add -A
git commit -m "CP4: evaluate heldout"
git push
```

Thứ tự bắt buộc: commit `CP4: lock protocol` phải nằm **trước** commit `CP4: evaluate heldout`.

## 6. Hoàn thiện báo cáo và nộp

1. Điền số thật vào `submission/REPORT.md` mục 3, 4, 5 và `submission/REFLECTION.md` câu 1, 2, 3, 4, 5: thay các chỗ `CHƯA ĐO` bằng số lấy từ `results/own/*_log.jsonl` (bước và 4 metric: `frac_reward_zero_std`, `completions/clipped_ratio`, `entropy`, `clip_ratio/region_mean`), `results/dev.json`, `results/metrics.json`, `results/hacking.json`. Ghi nguồn (tệp, step, ID) cho từng số. Không bịa số; chỗ nào không đo được thì giữ `CHƯA ĐO` kèm lý do.
2. Chạy:

```powershell
python run.py check CP5 --with-own
python evaluate.py --out results/score_public.json
python run.py submit-check
```

3. Thấy `SẴN SÀNG NỘP` thì:

```powershell
git add -A
git commit -m "CP5: report with GPU results"
git push
```

4. Kiểm lại trên GitHub: tab *Commits* có `CP4: lock protocol` trước `CP4: evaluate heldout`; mỗi file trong `adapters/` ≤ 50 MB; không có `.zip` hay token. Nộp link fork lên LMS (đã nộp ở Phase 1 thì không cần nộp lại, giảng viên chấm commit cuối cùng trước hạn trên `main`).

## 7. Nếu dùng Kaggle thay cho Colab

Các bước giống mục 2 đến 5, chỉ khác:

1. Xác minh số điện thoại cho tài khoản Kaggle.
2. Import `notebooks/02_train_kaggle.ipynb`; Settings: **Accelerator = GPU T4 x2 (không chọn P100)**, **Internet = On**.
3. Sửa `REPO_URL`, `STAGE = "dev"`, bấm *Save Version → Save & Run All (Commit)*. Chạy xong, vào tab *Output* tải `t3d22-dev.zip` (nằm trong `t3d22/`).
4. Pha B đổi `STAGE = "heldout"`, lưu và chạy lại; tải `t3d22-heldout.zip`.

## 8. Xử lý sự cố nhanh (trích từ GUIDE.md)

| Gặp | Làm |
|---|---|
| Preflight báo sai kiến trúc | Chọn T4, không chọn P100. |
| Không cài được torch hợp kiến trúc | Cài `torch==2.14.1` từ chỉ mục cu126 của PyTorch (ghi chú cuối `requirements-gpu.txt`), rồi chạy lại ô cài đặt. Trên Colab nếu pip nâng gói đang dùng thì *Runtime → Restart session* rồi chạy lại từ ô cấu hình. |
| `OutOfResources` (Triton) khi train | `pip uninstall -y flash-linear-attention fla-core` rồi chạy lại. Cảnh báo "falling back to its reference PyTorch implementation" là bình thường. |
| `grad_norm` NaN ở vài bước đầu | Bình thường với fp16; chỉ đáng lo nếu kéo dài sau khoảng bước 6. |
| Phiên bị ngắt | Chạy lại notebook từ đầu; profile đã train xong được bỏ qua nếu thư mục output còn (Colab: trên Drive; Kaggle: chỉ trong cùng phiên). |
| Held-out báo "Tệp đã đổi sau khi khóa protocol" | Lấy lại bản đã commit ở `CP4: lock protocol`: `git checkout <commit-lock> -- <tệp>`. |
| `submit-check` báo sửa tệp frozen ở `notebooks/` | `git checkout -- notebooks/<tệp>`. |
