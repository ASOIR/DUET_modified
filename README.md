# DUET 的 CCM 距離門檻

本專案修改自 [DUET](https://github.com/decisionintelligence/DUET)（KDD'25），在 CCM 的 channel 遮罩加入距離門檻超參數 `mask_tau`（`0` 為原版 DUET）。
修改內容與實驗結果見 [CHANGES.md](CHANGES.md)。

## 實驗環境

Windows 11、Python 3.11、PyTorch 2.11.0（CUDA 12.8），指令在 Git Bash 下執行。
原版 DUET 用 Python 3.8、PyTorch 2.4.1，這裡改用較新的 PyTorch，其他套件版本和 `requirements.txt` 相同。

## 安裝

```bash
git clone https://github.com/ASOIR/DUET_modified.git
cd DUET_modified
conda create -n DUET python=3.11 -y
conda activate DUET
# PyTorch：依顯卡選 CUDA 版本（https://pytorch.org/get-started/locally/），我們用 CUDA 12.8
pip install torch --index-url https://download.pytorch.org/whl/cu128
# DUET 需要的其他套件
pip install numpy==1.24.4 pandas==1.5.3 scipy==1.10.1 scikit-learn==1.3.2 statsmodels==0.14.1 \
  matplotlib==3.7.5 ray==2.10.0 tqdm==4.66.4 einops reformer-pytorch==1.4.4 \
  dash==2.17.0 dash-bootstrap-components==1.6.0
# 確認 GPU 可用：應印出版本、True 和顯卡名稱
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

不直接用 `pip install -r requirements.txt`：那是原始 DUET 的程式碼的，它會把 torch 換回 2.4.1，而其中的 `darts`、`salesforce_merlion`、`lightgbm` 只有其他 baseline 用得到。

## 資料集

使用 [TFB](https://github.com/decisionintelligence/TFB) 提供的前處理版本（和原版 DUET 相同），
從 [Google Drive](https://drive.google.com/file/d/1vgpOmAygokoUt235piWKUjfwao6KwLv7/view?usp=drive_link) 下載 `forecasting.zip`，
解壓縮到 `./dataset`，讓 csv 檔位於 `./dataset/forecasting/`（例如 `./dataset/forecasting/ETTh2.csv`）。
本專案用到 ETTh2（7 個 channel，[ETDataset](https://github.com/zhouhaoyi/ETDataset)）、Weather（21 個 channel，Max Planck 研究所氣象站）、Traffic（862 個 channel，加州 PeMS）。

## 如何執行

所有指令都在 repo 根目錄、用 Git Bash 執行（Linux / macOS 的 bash 也可以）。
入口是 `scripts/run_benchmark.py`，模型超參數用 `--model-hyper-params` 以 JSON 傳入；**在 JSON 裡加上 `"mask_tau": 0.5` 就是本專案的方法**，不加或設為 `0` 就是原版 DUET。

### 單次執行範例

ETTh2、預測長度 720、`mask_tau = 0.5`、seed 2021：

```bash
python ./scripts/run_benchmark.py --config-path "rolling_forecast_config.json" \
  --data-name-list "ETTh2.csv" --strategy-args '{"horizon": 720}' --model-name "duet.DUET" \
  --model-hyper-params '{"CI": 1, "batch_size": 32, "d_ff": 512, "d_model": 512, "dropout": 0, "e_layers": 1, "factor": 3, "fc_dropout": 0.3, "horizon": 720, "k": 2, "loss": "MAE", "lr": 0.0005, "lradj": "type1", "n_heads": 4, "norm": true, "num_epochs": 100, "num_experts": 4, "patch_len": 48, "patience": 5, "seq_len": 512, "mask_tau": 0.5}' \
  --seed 2021 --deterministic "full" --gpus 0 --num-workers 1 --timeout 60000 \
  --save-path "etth2_h720/DUET"
```

參數說明：

| 參數 | 意義 |
|---|---|
| `--data-name-list` | 資料集檔名（`dataset/forecasting/` 底下） |
| `--strategy-args` | 預測長度 `horizon` |
| `--model-hyper-params` | DUET 的超參數；`mask_tau` 是本專案新增的距離門檻 |
| `--seed` | 隨機種子 |
| `--deterministic "full"` | 使用確定性的 CUDA 運算，讓同一個 seed 可重現 |
| `--gpus 0` | 使用第 0 張 GPU |
| `--save-path` | 結果存放在 `result/<save-path>/` |

### 重現全部實驗

CHANGES.md 的結果是 3 個資料集 × 3 個設定（`mask_tau` = 0、0.5、1.0）× 10 個 seed（2021–2030），共 90 次執行。
除了 `mask_tau`，超參數都是原版 DUET 的官方設定（`scripts/multivariate_forecast/<資料集>_script/DUET.sh` 中預測長度 720 那一行）。
把下面的內容存成 `run_all.sh`，在 repo 根目錄執行 `bash run_all.sh`：

```bash
#!/usr/bin/env bash
set -u
HORIZON=720
declare -A HP
HP[ETTh2]='"CI": 1, "batch_size": 32, "d_ff": 512, "d_model": 512, "dropout": 0, "e_layers": 1, "factor": 3, "fc_dropout": 0.3, "horizon": 720, "k": 2, "loss": "MAE", "lr": 0.0005, "lradj": "type1", "n_heads": 4, "norm": true, "num_epochs": 100, "num_experts": 4, "patch_len": 48, "patience": 5, "seq_len": 512'
HP[Weather]='"CI": 1, "batch_size": 256, "d_ff": 512, "d_model": 512, "e_layers": 2, "factor": 3, "horizon": 720, "k": 2, "loss": "MAE", "lr": 0.0005, "lradj": "type1", "n_heads": 1, "norm": true, "num_epochs": 100, "num_experts": 4, "patch_len": 48, "patience": 5, "seq_len": 336'
HP[Traffic]='"CI": 1, "batch_size": 16, "d_ff": 1024, "d_model": 512, "dropout": 0, "e_layers": 4, "factor": 3, "fc_dropout": 0, "horizon": 720, "k": 2, "loss": "MAE", "lr": 0.0005, "lradj": "type1", "n_heads": 1, "norm": true, "normalization": true, "num_epochs": 10, "num_experts": 4, "patch_len": 48, "patience": 3, "seq_len": 512'

mkdir -p logs
for DATASET in ETTh2 Weather Traffic; do
  NAME="$(echo "$DATASET" | tr '[:upper:]' '[:lower:]')_h${HORIZON}"
  for SEED in 2021 2022 2023 2024 2025 2026 2027 2028 2029 2030; do
    for TAU in 0.0 0.5 1.0; do
      echo "$(date '+%F %T') $DATASET seed=$SEED mask_tau=$TAU"
      python ./scripts/run_benchmark.py --config-path "rolling_forecast_config.json" \
        --data-name-list "${DATASET}.csv" --strategy-args "{\"horizon\": ${HORIZON}}" \
        --model-name "duet.DUET" --model-hyper-params "{${HP[$DATASET]}, \"mask_tau\": ${TAU}}" \
        --seed "$SEED" --deterministic "full" --gpus 0 --num-workers 1 --timeout 60000 \
        --save-path "${NAME}/DUET" > "logs/${NAME}_tau${TAU}_s${SEED}.log" 2>&1
    done
  done
done
```

## 讀取結果

每次執行的結果會壓縮成 `result/<save-path>/*.csv.tar.gz`，裡面的 csv 每一列是一次執行，重要欄位：

| 欄位 | 意義 |
|---|---|
| `mse_norm` | test set 上的 MSE（正規化後的資料） |
| `mae_norm` | test set 上的 MAE（正規化後的資料） |
| `model_params` | 這次執行的超參數（JSON），可從中取出 `mask_tau` |

CHANGES.md 報告的 Test MSE / MAE 就是 `mse_norm` / `mae_norm`，完整結果見 [CHANGES.md](CHANGES.md)。下面的程式把同一個資料夾的結果依 `mask_tau` 分組，算出平均、標準差和次數：

```python
# collect.py，用法：python collect.py etth2_h720
import glob, io, json, sys, tarfile
import pandas as pd

rows = []
for path in glob.glob(f"result/{sys.argv[1]}/DUET/*.csv.tar.gz"):
    with tarfile.open(path) as tf:
        for m in tf.getmembers():
            df = pd.read_csv(io.BytesIO(tf.extractfile(m).read()))
            for _, r in df.iterrows():
                hp = json.loads(r["model_params"])
                rows.append({"mask_tau": hp.get("mask_tau", 0.0), "mse": r["mse_norm"], "mae": r["mae_norm"]})
res = pd.DataFrame(rows)
print(res.groupby("mask_tau").agg(["mean", "std", "count"]).round(4))
```

同一個資料夾如果重跑過同樣的設定，會有重複的結果；重跑前請先刪掉舊的 `result/<save-path>/`。

## 程式碼來源
程式碼基於 [DUET](https://github.com/decisionintelligence/DUET)（KDD'25）和 [TFB](https://github.com/decisionintelligence/TFB)（VLDB'24），授權見 [LICENSE](LICENSE)。
