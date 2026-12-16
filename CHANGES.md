# 對原版 DUET 的修改

## 動機

DUET 的 CCM（Channel Clustering Module）用 channel 之間的頻譜距離決定哪些 channel 可以互相做 attention：

```
d_ij = ||A (|rFFT(x_i)| − |rFFT(x_j)|)||²
P_ij = (1/d_ij) / max_k (1/d_ik)      ← 每一列除以該列最大值（row-max normalization）
mask ~ Bernoulli(P)                   （Gumbel-softmax 取樣）
```

row-max normalization 只看相對距離：一個和所有 channel 都很遠的獨立 channel，只要「最不遠」的那個鄰居存在，
它那一列的 P 仍會被拉到接近 1，於是它會和許多 channel 相連。我們加一個以距離本身為準的門檻，把太遠的 channel 對切掉。

## 修改內容

只新增一個超參數 `mask_tau`，預設 `0.0`，也就是原版 DUET，行為完全不變。

| 檔案 | 修改 |
|---|---|
| `ts_benchmark/baselines/duet/utils/masked_attention.py` | `Mahalanobis_mask` 新增參數 `mask_tau`；`calculate_prob_distance` 多回傳距離 `dist`；`forward` 在取樣後套用門檻 |
| `ts_benchmark/baselines/duet/models/duet_model.py` | 建立 `Mahalanobis_mask` 時傳入 `config.mask_tau` |
| `ts_benchmark/baselines/duet/duet.py` | `MODEL_HYPER_PARAMS` 新增 `"mask_tau": 0.0` |

門檻的規則：對每個樣本，計算所有非對角距離的中位數 `median`，

```
d_ij ≥ mask_tau × median  →  把 (i, j) 從遮罩中切掉
對角線（channel 自己）永遠保留
```

```python
if self.mask_tau > 0:
    dist = dist.detach()
    eye = torch.eye(dist.shape[-1], dtype=torch.bool, device=dist.device)
    median = dist[:, ~eye].median(dim=-1).values.view(-1, 1, 1)
    keep = (dist < self.mask_tau * median) | eye
    sample = sample * keep.to(sample.dtype)
```

中位數的計算範圍：

- `dist` 的形狀是 `[B, C, C]`（B 為 batch 大小，C 為 channel 數）。batch 裡每個樣本（一段輸入視窗）各算一個中位數。
- 範圍是該樣本整個 C × C 距離矩陣的所有非對角元素，共 C(C − 1) 個。(i, j) 和 (j, i) 都算在內；因為距離對稱，結果等同於對所有 channel 對取中位數。
- 不是逐列（每個 channel 各自一個中位數），也不是整個 batch 或整個資料集共用一個。
- 距離用的是當下這一步的 `A`，每次 forward 都重新計算。
- C(C − 1) 一定是偶數，`torch.median` 會回傳兩個中間值裡較小的那個，不取平均。

設計上的幾個選擇：

- **在取樣之後才切**：如果直接把 P 設成 0，Gumbel 取樣裡的 `log(p / (1 − p))` 會變成 −∞。
- **用中位數當基準**：讓門檻對距離的整體尺度不敏感，`mask_tau` 在不同資料集之間可以共用。
- **門檻本身不回傳梯度**（`dist.detach()`）：被保留的 channel 對的梯度和原版一樣，透過 Gumbel 取樣回傳給 `A`。
- 訓練和測試都套用同一個門檻。

## 使用方式

在 `--model-hyper-params` 加上 `mask_tau` 即可，例如：

```bash
python ./scripts/run_benchmark.py --config-path "rolling_forecast_config.json" \
  --data-name-list "ETTh2.csv" --strategy-args '{"horizon": 96}' --model-name "duet.DUET" \
  --model-hyper-params '{"CI": 1, "batch_size": 32, "d_ff": 512, "d_model": 256, "dropout": 0.15, "e_layers": 1, "factor": 3, "horizon": 96, "k": 2, "loss": "MAE", "lr": 0.0001, "lradj": "type1", "n_heads": 1, "norm": true, "num_epochs": 100, "num_experts": 4, "patch_len": 48, "patience": 5, "seq_len": 512, "mask_tau": 0.5}' \
  --seed 2021 --deterministic "full" --gpus 0 --num-workers 1 --timeout 60000 --save-path "ETTh2/DUET_tau0.5"
```

其餘超參數沿用 `scripts/multivariate_forecast/<資料集>_script/DUET.sh` 的官方設定。

## 實驗結果

選 720 的動機：跑長預測之前，我們預期 channel 遮罩的影響在長預測時可能會變大。
長預測對雜訊比較敏感，遠距離、不相關的 channel 連線帶來的干擾，可能在長預測時影響更大。
基於這個假設，我們在 ETTh2 和 Weather 上加跑預測長度 336 和 720（各 3 個 seed）。
720 的初步結果中 τ = 0.5 比原版略好，於是我們以 720 作為主要設定，把 ETTh2 和 Weather 補到 10 個 seed，檢查改善是否穩定。
Traffic 也用 720，讓三個資料集在同一個設定下比較。

預測長度 720，超參數用各資料集的官方設定
三個資料集每個設定都跑 10 個 seed（2021–2030），數值為平均 ± 標準差。
MSE / MAE 是正規化後資料上的誤差；Val loss 是驗證集上最好的 loss（訓練用的 MAE loss）。
「MSE 相對 original」是 test MSE 平均相對原版的變化，負值代表較好。

| 資料集 | 模型 | Test MSE | Test MAE | Val loss | MSE 相對 original |
|---|---|---|---|---|---|
| ETTh2 | original | 0.3946 ± 0.0059 | 0.4310 ± 0.0039 | 0.5775 ± 0.0063 | – |
| ETTh2 | τ = 0.5 | 0.3930 ± 0.0068 | 0.4293 ± 0.0047 | 0.5850 ± 0.0073 | -0.4% |
| ETTh2 | τ = 1.0 | 0.3937 ± 0.0062 | 0.4297 ± 0.0041 | 0.5809 ± 0.0062 | -0.2% |
| Weather | original | 0.3063 ± 0.0021 | 0.3190 ± 0.0014 | 0.4241 ± 0.0015 | – |
| Weather | τ = 0.5 | 0.3053 ± 0.0019 | 0.3187 ± 0.0010 | 0.4244 ± 0.0013 | -0.3% |
| Weather | τ = 1.0 | 0.3053 ± 0.0019 | 0.3186 ± 0.0010 | 0.4238 ± 0.0014 | -0.3% |
| Traffic | original | 0.4342 ± 0.0018 | 0.2776 ± 0.0002 | 0.2300 ± 0.0002 | – |
| Traffic | τ = 0.5 | 0.4367 ± 0.0022 | 0.2780 ± 0.0004 | 0.2304 ± 0.0002 | +0.6% |
| Traffic | τ = 1.0 | 0.4356 ± 0.0015 | 0.2777 ± 0.0002 | 0.2303 ± 0.0003 | +0.3% |

預測長度 720 下，和原版相比，τ = 0.5 與 τ = 1.0 在 ETTh2 和 Weather 上讓 test MSE 降低 0.2–0.4%，在 Traffic 上增加 0.3–0.6%，幅度都在 1% 以內。
以同一個 seed 配對做 t 檢定（test MSE），p 值為：ETTh2 0.54（τ = 0.5）、0.45（τ = 1.0）；Weather 0.023、0.035；Traffic 0.017、0.063。
我們一共做了 6 組比較（3 個資料集 × 2 個 τ），以 Bonferroni 校正後的門檻 0.05 / 6 ≈ 0.008 來看，各組差異都不足以視為顯著。

在較短的預測長度（96、336）下，τ = 0.5 和原版的 test MSE 差距同樣在 ±0.4% 以內（96：ETTh2 −0.0%、Weather +0.2%；336：ETTh2 +0.4%、Weather +0.2%，各 3 個 seed）。
