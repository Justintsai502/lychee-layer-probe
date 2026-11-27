# 換一個新模型跑「聲音 vs 句子」layer probe

這份文件給要把 Lychee-FD / BayLing-Duplex 做過的 layer probe 套到**新模型**的 agent。
做的事：同一批 TTS 音檔（25 個聲音 × 同樣 30 句話）餵進新模型的聆聽狀態，存每一層的
hidden state（對講話區段取平均），再用本 repo 現成的分析程式算：

- 同一人 / 不同句、不同人 / 同一句、不同人 / 不同句 三種配對的 cos similarity
- 聲音 vs 句子的變異分解（acoustic_share）、speaker linear probe
- speaker verification EER（含「不同人同一句」的 hard impostor）

Lychee / BayLing 的結果在 `docs/results.md`、`results/{lychee,bayling}{,_eer}.json`，
新模型的結果要能直接和它們放在同一張圖上比。

---

## 1. 資料在 server 上的位置

Server：H200 叢集，個人目錄 `/work/b12901015`。兩個 repo 並排放：

```
/work/b12901015/
  bayling-speaker-probe/                 產生音檔的 repo（只讀，不要寫）
    work/tts/manifest.kept.jsonl         通過 QC 的音檔清單（README 記載 980 條）
    work/tts/wavs/<speaker>/<sentence_id>_t<take>.wav     音檔本體
    work/features/baselines.npz          ECAPA / Mimi 的 baseline 特徵
    work/features/bayling_silence.npz    BayLing 各層特徵
  lychee-layer-probe/                    本 repo（分析程式、結果）
    work/features/lychee.npz             Lychee trunk + 分支各層特徵
    work/features/lychee_encoder.npz     Lychee audio encoder 各層特徵
```

以上路徑是程式碼裡寫死的預設值（`lyprobe/common.py` 的 `SIBLING_*`）和兩個 README
記載的位置；**我沒有在 server 上重新 ls 確認過**，開工前先檢查：

```bash
ls /work/b12901015/bayling-speaker-probe/work/tts/ | head
wc -l /work/b12901015/bayling-speaker-probe/work/tts/manifest.kept.jsonl
ls /work/b12901015/bayling-speaker-probe/work/features/
```

### manifest 一行長這樣（`spkprobe/tts_clone.py` 寫的）

```json
{"utt_id": "...", "speaker": "<voice 名稱>", "sentence_id": "<句子 id>", "take": 0,
 "text": "<Harvard 句子原文>", "wav": "wavs/<speaker>/<sentence_id>_t0.wav",
 "ref_wav": "<voice prompt>", "ref_text": "...", "x_vector_only": false}
```

- `wav` 是**相對於 manifest 所在資料夾**（`work/tts/`）的路徑。
- 音檔是 Qwen3-TTS 1.7B clone 出來的。分析時只保留能組成完整表格的子集：
  **25 個 speaker × 30 個 sentence = 750 段**（`lyprobe/common.py::complete_grid` 自動挑）。

### baselines.npz

key 為 `feat_<名稱>`（例如 ECAPA、Mimi 各 codebook 組合）加上 `utt_id`。分析時自動讀、
自動對齊，不需要重算。

---

## 2. 新模型要產出的特徵檔（介面合約）

分析程式只吃 `.npz`，用 `np.load(..., allow_pickle=False)` 讀，所以**字串要存成 numpy
unicode 陣列（`np.array([...], dtype=str)`），不能是 object 陣列**。

### 格式 A：每層維度相同（LLM 的各層）→ 給 `analyze.py` 和 `analyze_eer.py --llm`

| key | shape / 型別 | 內容 |
|---|---|---|
| `pooled` | `[N, P, D]` float16/32 | N 段音檔 × P 個量測點 × D 維，對講話區段取平均 |
| `utt_id` | `[N]` str | 對應 manifest 的 `utt_id`（用來和 baseline 對齊） |
| `speaker` | `[N]` str | manifest 的 `speaker` |
| `sentence_id` | `[N]` str | manifest 的 `sentence_id` |
| `point_names` | `[P]` str | 例如 `layer_0` … `layer_32`（0 = embedding 輸出） |
| `point_depths` | `[P]` int | 離輸入 embedding 幾層；encoder 用負數 |
| `point_track` | `[P]` str | 例如 `trunk`；有分支就用分支名 |
| `meta` | 0-d str（JSON） | 至少要有 `{"model": "<模型名>"}`；結果檔名預設取 model 名第一個詞的小寫 |

缺 `point_names` 等三個 key 時，`analyze.py` 會當成 `layer_0..P-1`、全部 `trunk`。

### 格式 B：每層維度不同（例如 audio encoder）→ 給 `analyze_eer.py --encoder`

| key | 內容 |
|---|---|
| `X_0`, `X_1`, … | 每個量測點一個 `[N, D_k]` 陣列 |
| `point_names`, `point_depths`, `point_track`, `utt_id`, `speaker`, `sentence_id`, `meta` | 同上 |

範本：`lyprobe/extract_lychee.py`（格式 A）、`lyprobe/extract_lychee_encoder.py::save_points`（格式 B）。
新模型的抽特徵程式照這兩個寫，輸出放 `work/features/<model>.npz`。

---

## 3. 前處理：要和 Lychee / BayLing 一樣才能比

照 `lyprobe/extract_lychee.py` + `lyprobe/layout.py`：

1. `load_audio(path, sr=模型取樣率)`：單聲道 float32，重取樣。
2. `trim_silence(x, sr)`：去頭尾靜音（峰值 −40 dB 或 −50 dBFS 取高者為門檻，尾端多留 20 ms）。
3. **前面補 1.6 s 靜音**，尾端補零到模型的 chunk 邊界（`prepare_waveform`，Lychee 是 4 個 0.4 s chunk）。
4. 用模型**聆聽狀態**的真實輸入格式餵進去（Lychee：system prompt + 每 chunk 的
   text_pad / stoken_pad / control 通道；BayLing：assistant 通道放 `[SILENCE]`）。
   新模型要去讀它自己的推論 / 訓練程式碼確認聆聽時的輸入長怎樣，**不要自己發明**。
5. 拿每一層 hidden state（`output_hidden_states=True`，index 0 = embedding 輸出），
   **只對講話區段的位置取平均**：和語音時間重疊 ≥ 50% 的 frame / token
   （`speech_slot_mask(..., min_overlap=0.5)`），前面那 1.6 s 靜音不算。
6. 有 audio encoder 的模型，encoder 各層另外存成格式 B（Lychee 是每 0.4 s 窗獨立編碼，照模型本身的串流方式）。

---

## 4. 怎麼跑

### 4.1 環境

```bash
cd /work/b12901015/lychee-layer-probe && git pull
PY=/work/b12901015/conda/envs/spkprobe/bin/python      # spkprobe env；下面的 python 都用 $PY
```

- 模型、cache、log 全部放在 repo 內（`models/`、`cache/`、`work/`，都已 git-ignore）。
  程式開頭呼叫 `lyprobe.common.setup_project_cache()`，會把 `HF_HOME` 等指到 `cache/`。
  **不要把任何東西寫到 repo 以外**（bayling-speaker-probe 只讀）。
- 下載模型：`HF_HOME=$PWD/cache/huggingface hf download <repo> --local-dir models/<name>`

### 4.2 抽特徵（GPU，用 sbatch；login node 的 tmux 會被砍）

先寫 `lyprobe/extract_<model>.py`（照第 2、3 節），用 `--limit 6` 先 smoke：

```bash
sbatch -A ACD115240 -p dev --gres=gpu:1 -c 12 --mem=64G -t 02:00:00 -J probe_new \
  -o work/logs/sbatch_%j.out \
  --wrap "$PY -u lyprobe/extract_<model>.py --limit 6 --out work/features/<model>_smoke.npz"
```

確認沒問題再跑全部（拿掉 `--limit`，輸出 `work/features/<model>.npz`）。

### 4.3 分析（CPU 即可，幾分鐘；不需要模型）

```bash
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8   # 否則 BLAS 會開滿整台機器的執行緒

# 變異分解 + speaker probe + 三種配對 cos  -> results/<name>.json
$PY -u lyprobe/analyze.py --features work/features/<model>.npz --name <name>

# speaker verification EER（--encoder 可省略）-> results/<name>_eer.json
$PY -u lyprobe/analyze_eer.py --llm work/features/<model>.npz \
    --encoder work/features/<model>_encoder.npz --name <name>
```

- 少於 3 個 speaker 或 3 個 sentence（例如 smoke）時，`analyze.py` 會警告並把結果寫到
  `work/results/<name>_DEGENERATE.json`，不會覆蓋 `results/`。
- 印出的第一行要是 `750 clips | 25 speakers x 30 sentences`，不是的話代表 `utt_id` 對不上 manifest。

### 4.4 回傳結果

只 commit `results/<name>.json` 和 `results/<name>_eer.json`（特徵 npz 不進 git）：

```bash
git add results/<name>.json results/<name>_eer.json && git commit -m "probe: <name>" && git push
```

畫圖在筆電上：`python lyprobe/plot_eer.py`（自動讀 `results/*_eer.json`）、
`python lyprobe/plot_results.py results/<name>.json`。

---

## 5. 各輸出欄位的意思

| 欄位 | 意思 |
|---|---|
| `s_spk` | 同一人、不同句子的平均 cos（每維 z-score 後） |
| `s_txt` | 不同人、同一句子的平均 cos |
| `s_none` | 不同人、不同句子的平均 cos（基準） |
| `s_spk - s_none` | 聲音帶來的加分（`docs/results.md` 第 5 節畫的就是這個） |
| `*_raw` | 不做 z-score 的 cos；hidden state 有共同主方向，全部擠在 0.75–1，不用來下結論 |
| `acoustic_share` | 這層的可解釋變異中，聲音佔多少（扣掉 chance）；1 = 全是聲音，0 = 全是句子 |
| `eta_spk` / `eta_sent` | 聲音 / 句子各解釋多少變異 |
| `spk_acc` | Ridge probe 讀出 speaker 的準確率（依句子分組 CV；chance 0.04） |
| `eer_cos` / `eer_wccn` | speaker verification EER（cos 直接比 / PCA200+WCCN、speaker-disjoint 5 fold） |
| `eer_*_hard` | impostor 換成「不同人說同一句」；> 0.5 代表這層比對的是句子不是聲音 |

### 用來檢查有沒有跑對的參考值

| | acoustic_share | spk_acc | s_spk − s_none | eer_wccn | eer_wccn_hard |
|---|---|---|---|---|---|
| Lychee encoder 第 1 層 | – | – | – | 0.069 | 0.110 |
| Lychee trunk_1 | 0.166 | 0.704 | +0.108 | 0.220 | 0.428 |
| Lychee trunk_28 | 0.009 | 0.123 | ≈ +0.01 | 0.360 | 0.819 |
| BayLing layer 2 | 0.322 | 0.520 | +0.136 | – | – |
| ECAPA | 0.924 | 0.997 | +0.55 | 0.027 | 0.041 |
| Mimi CB2-8 | 0.759 | 0.880 | +0.35 | 0.184（acoustic） | 0.221 |

baseline（ECAPA、Mimi）每次分析都會重算一遍，**新模型跑出來的 ECAPA 數字要和上表一樣**，
不一樣就代表音檔子集或對齊出錯。

---

## 6. 注意事項

- 聆聽狀態的輸入格式是結果能不能比的關鍵，一定要從新模型自己的程式碼確認，寫進 npz 的 `meta`。
- 音檔是 TTS clone 的乾淨聲音、整段取平均；結論只代表「話語層級的說話者資訊」。
- probe 只代表「讀得出來」，不代表模型有用到。
- 第一次在 GPU 上跑任何新程式都先 `--limit 6` smoke。
