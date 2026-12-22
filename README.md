# MNIST 手寫數字辨識與知識蒸餾

以 PyTorch 重現 Hinton、Vinyals 與 Dean（2015）[Distilling the Knowledge in a Neural Network 第 3 節](https://arxiv.org/pdf/1503.02531#page=3) 的 MNIST 實驗，檢驗相同大小的學生模型能否從教師的機率分布學到更多。這份實作涵蓋手寫數字辨識，未重跑語音辨識與 JFT 影像分類。

**三次實驗中，蒸餾學生都優於一般學生。** 每 10,000 張測試圖平均少錯 50.33 張，正確率提高 **0.503 ± 0.163 個百分點**（平均值 ± 樣本標準差）。原論文少錯 72 張，本次重現了改善方向，改善幅度較小。

## 核心結果

表中數字為錯誤張數，越低越好。每個種子的兩個學生使用相同的初始權重、圖片順序和訓練輪數。

| 測試條件 | 教師模型 | 一般學生 | 蒸餾學生 | 蒸餾後少錯 |
|:--|--:|--:|--:|--:|
| 原論文 | 67 | 146 | 74 | 72 |
| 種子 42 | 79 | 147 | 84 | 63 |
| 種子 43 | 75 | 134 | 102 | 32 |
| 種子 44 | 76 | 147 | 91 | 56 |
| **實測平均** | **76.67** | **142.67** | **92.33** | **50.33** |

![不同隨機種子下，蒸餾學生較一般學生分別少錯 63、32、56 張](results/paired.png)

三次皆使用同一批測試圖。逐張配對後，蒸餾學生將 238 次錯答改對，也把 87 次正確答案改錯。每次平均淨改善為 (238 − 87) ÷ 3。差值以四捨五入前的數字計算。

[核心統計](results/core_summary.csv) · [逐種子配對](results/pairs.csv) · [配對摘要](results/paired_summary.csv) · [各數字混淆矩陣](results/per_digit.csv)

## 不用 GPU，先核對結果

下載本專案並解壓縮，在專案根目錄以 Python 3.11 或更新版本執行下列指令。只用 Python 標準函式庫，不需網路。

```bash
python check_results.py
```

[核對程式](check_results.py) 從 1,230 列逐類統計重建 123 次評估的錯誤數，並交叉核對其餘 CSV。這一步驗證表格之間的一致性。若要驗證模型本身，請依下方步驟重新訓練並載入權重。

## 學生如何向教師學習

教師先學會辨識 0 到 9。當一張 2 看起來有點像 3 時，真實標籤只告訴學生答案是 2。教師給十個類別的機率則讓學生知道，這個 2 還有哪些容易混淆的答案。

- **EXP01 教師**有兩個各 1,200 單元的 ReLU 隱藏層。訓練時隨機平移影像，每軸最多 2 像素。輸入與隱藏層的 Dropout 分別為 0.2、0.5，每個神經元的輸入權重 L2 範數上限為 3。
- **EXP02 一般學生**有兩個各 800 單元的 ReLU 隱藏層，僅用真實標籤計算交叉熵。學生不平移影像，不加 Dropout 或權重範數限制。
- **EXP03 蒸餾學生**沿用一般學生的架構，另外學習固定教師對原圖的輸出。推論時只需載入學生。

令 $v$ 為教師分數，$z$ 為學生分數，$y$ 為正確類別。兩者以相同溫度 $T$ 計算機率。

$$
p_T = \operatorname{softmax}(v/T), \qquad q_T = \operatorname{softmax}(z/T)
$$

$$
L=(1-\alpha)\,\operatorname{CE}(z,y)+\alpha T^2 D_{\mathrm{KL}}(p_T\,\Vert\,q_T)
$$

第一項讓學生答對，第二項比較師生對各數字的判斷。高溫讓機率分布更平緩，乘上 $T^2$ 補償梯度縮小的影響。核心實驗固定 $T=20$、$\alpha=0.9$，推論時 $T=1$。公式對應 [models.py](models.py) 的 `objective`，訓練迴圈見 [train.py](train.py)。

## 延伸實驗

### 學生模型寬度與溫度

EXP04 與 EXP07 共用以下網格。每格為三個種子平均錯誤張數，顏色越深代表錯得越多。下方展開表格中的粗體表示各列觀察到的最低值。這些數據用於描述趨勢，沒有依測試集改選核心實驗的設定。

![熱力圖顯示五種學生寬度和七種蒸餾溫度的平均錯誤數與標準差](results/heatmap.png)

<details>
<summary>展開查看 35 格的平均錯誤張數</summary>

| 每層單元 | T = 1 | T = 2 | T = 4 | T = 8 | T = 10 | T = 20 | T = 40 |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 30 | 296.00 | **261.67** | 281.00 | 333.67 | 319.67 | 364.33 | 367.00 |
| 100 | 174.33 | 154.00 | **146.67** | 150.67 | 156.67 | 157.00 | 160.67 |
| 300 | 118.33 | 102.33 | **98.67** | 100.33 | 104.67 | 100.33 | 101.33 |
| 500 | 108.00 | **92.33** | 93.33 | 96.33 | 96.00 | 97.33 | 96.67 |
| 800 | 107.00 | 90.00 | **89.67** | 93.67 | 92.00 | 92.33 | 94.00 |

</details>

每層只有 30 個單元時，溫度 2 比溫度 20 平均少錯約 103 張。每層達 300 個單元後，同一列的溫度 10、20、40 三組之間最多相差約 4.33 張。[查看 35 組原始統計與標準差](results/grid_cells.csv) · [按學生寬度分組的溫度曲線](results/temperature.png)

### 限制學生可以看到的數字

教師使用全部訓練資料，兩個特殊組的學生各自從頭訓練，保留十個輸出類別。校正值沿用論文，僅於測試時調整分數，不重新訓練。

| 實驗 | 固定校正 | 校正前 | 校正後 |
|:--|:--|--:|--:|
| EXP05 移除所有 3，觀察 3 的召回率 | 3 的分數加 3.5 | 94.62% | 99.60% |
| EXP05 全部測試圖的平均錯誤數 | 同上 | 130 張 | 122 張 |
| EXP06 只看 7 和 8，觀察整體錯誤率 | 7、8 的分數各減 7.6 | 28.75% | 11.41% |

EXP05 校正後，種子 42 多錯 6 張、43 持平、44 少錯 30 張。提高 3 的召回率也增加了其他數字被判成 3 的機會。[逐種子資料](results/special.csv) · [彙整統計](results/special_summary.csv)

### 參數量與推論時間

EXP08 在 RTX 4060 Ti 16 GB 上載入種子 42 的模型。使用相同的 FP32 合成輸入，每批 256 筆，暖機 100 次後，以 CUDA Events 計時 500 次。

| 模型 | 參數量 | 每批時間中位數 | 每批時間第 95 百分位數 |
|:--|--:|--:|--:|
| 教師 | 2,395,210 | 0.1982 ms | 0.2619 ms |
| 一般學生 | 1,276,810 | 0.1812 ms | 0.3642 ms |
| 蒸餾學生 | 1,276,810 | 0.2848 ms | 0.4939 ms |

隱藏層縮小讓兩個學生的參數量都減少 46.69%。這次蒸餾學生未測得加速，單次量測也不足以推論蒸餾會讓模型變慢。計時僅包括 GPU 的批次運算。[效能資料](results/performance.csv)

## 從頭重現

以下以 Windows PowerShell 為例。正式實驗使用 Python 3.11、PyTorch 2.11.0 + CUDA 12.8 和 NVIDIA RTX 4060 Ti 16 GB。訓練需要 NVIDIA CUDA、可執行的 `nvidia-smi` 和足夠的檢查點儲存空間。初次執行會下載並檢查 MNIST。

```powershell
git clone https://github.com/speedlin1006/Knowledge-Distillation-MNIST.git
cd Knowledge-Distillation-MNIST
py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt
& $py -m pip check
& $py run.py check
& $py run.py smoke
& $py -m unittest -v test_kd test_phase2
```

### 先跑核心對照

```powershell
& $py -u run.py core --seed 42
& $py verify.py 42
```

訓練集 60,000 張，測試集 10,000 張。每張 28 × 28 灰階圖展開為 784 維並除以 255。教師訓練 200 輪，學生訓練 120 輪。使用 Adam、批次 256，學習率由 0.001 餘弦退火至 0.00002。原文沒有完整指定訓練參數，輪數、優化器、損失權重等為本次設定。只以最後一輪權重評估。

### 重跑全部實驗

下列指令沿用已完成且設定相符的模型。若中斷，可從同一指令續跑。逐輪儲存權重會占用數十 GiB。

```powershell
foreach ($s in 42, 43, 44) {
    & $py -u run.py core --seed $s
    if ($LASTEXITCODE) { throw "Core training failed" }
    & $py verify.py $s
    if ($LASTEXITCODE) { throw "Core verification failed" }
    foreach ($job in 'EXP05', 'EXP06') {
        & $py -u run.py $job --seed $s
        if ($LASTEXITCODE) { throw "Subset training failed" }
    }
}
& $py -u run.py EXP04 --all-grid
if ($LASTEXITCODE) { throw "Grid training failed" }
& $py run.py grid-report
& $py run.py EXP08 --seed 42
& $py phase2_audit.py
```

35 組設定各跑 3 個種子，105 筆網格結果含 3 筆核心 EXP03。合計 9 個核心模型、6 個特殊模型及 102 個額外網格模型，共 117 個模型。再為特殊模型各做一次固定校正，合計 123 次評估。

- [settings.json](settings.json) 控制訓練設定。[reference_configs.json](reference_configs.json) 保存核對基準，方便獨立驗收。
- `results/` 保存本次實測值。新訓練產物另存於 `runs/`，曲線、混淆矩陣、逐張預測和網格熱力圖輸出至 `reports/`。不隨專案散布原始影像、模型權重或個人環境紀錄。
- 公開版沿用原有網路、損失函數、訓練迴圈和超參數。為方便重跑，指定顯卡型號改為選用條件，驗收改讀公開設定。不同硬體或軟體環境可能產生不同結果。

## 參考資料

- Hinton, G., Vinyals, O., & Dean, J. (2015). [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531).
- [PyTorch 知識蒸餾教學](https://docs.pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html)與 [MNIST 下載及校驗程式](mnist.py)。
- 實驗設計對照了 [TU Delft 重現筆記本](https://github.com/pradyot-09/Deep-Learning-Reproducibility-Project/blob/517ab4af3e1909b19bdafc54a2f05faed86ad509/distillation.ipynb)與 [poperson1205 的知識蒸餾實作](https://github.com/poperson1205/knowledge_distillation)。本專案為獨立重現，表中實測值來自本次訓練。
