# 動態放大器 / 浮動反相器放大器（FIA）：行為模型

## 目的
在設計電晶體之前，先弄清楚電荷域積分放大器（FIA 與傳統 NMOS 動態放大器）的增益由什麼決定、對 PVT 有多敏感、雜訊多大、共模怎麼處理，以及它拿去當 **pipelined-SAR 殘值放大器** 或 **NS-SAR 積分器** 時，增益誤差會讓 SNDR 掉多少。同時比較「不做增益穩定」與「比例式（reservoir ratio）」、「replica 定時」兩種穩定方法。

## 怎麼跑
```bash
cd fia_dynamic_amp
python3 -m unittest discover -s tests   # 13 個檢查，約 2 秒
python3 sweeps.py                        # results.json + fig1..fig5，約 25–35 秒
```

## 模型
- **元件**：簡化 EKV（一條式子涵蓋弱/中/強反轉，正向減反向電流，加通道長度調變 λ）。PVT 參數：Vth、遷移率 β、溫度（Ut、Vth 溫度係數 −0.8 mV/K、μ ∝ T^−1.5）、VDD。
- **FIA**：每一邊一個 CMOS 反相器（NMOS 源極接 reservoir 下板 VB，PMOS 源極接上板 VT），輸出各接 CL 到地。重置時 Cres 充到 VDD、輸出重置到 VDD/2、輸入共模 = VDD/2。積分時 Cres 浮接，兩板各有 Cpar（= 3% Cres）到地；每一步解兩板的 2×2 電荷方程。因為浮接電容上板流出的電流必須等於流進下板的電流，PMOS 總電流被迫等於 NMOS 總電流 → **輸出共模自動穩定**；Cres 放電 → VT−VB 下降 → 電流自己變小（自限）。
- **傳統 NMOS 動態放大器（DA）**：NMOS 差動對，輸出預充到 VDD，源極接地，固定時間或「輸出共模下降 ΔV 就停」（CM-timed）。
- **雜訊**：四個電晶體各注入 4kTγ·gm(t) 的白電流雜訊（gm 隨時間更新），蒙地卡羅；輸出重置 kT/C 用解析式。
- **增益穩定方案**（都在 TT/27 °C/0.9 V 調到增益 8）：
  1. FIA 固定時間（無穩定）；
  2. FIA reservoir-ratio：小 Cres（92 fF）跑長時間 8 ns，增益由 Cres/CL 與 gm/I 決定；
  3. FIA + replica 定時：一顆複製 FIA 輸入 25 mV，輸出到 8×25 mV 時停止所有積分；replica 與主放大器之間有局部不匹配（σVth = 3 mV、σβ = 1%，各 40 個樣本）；
  4. 同上但 replica 完全匹配（看系統性下限）；
  5. NMOS DA 固定時間；6. NMOS DA CM-timed（ΔV = 0.4 V）。
- **ADC 用途**：12-bit 兩級 pipelined SAR（4 bit + 9 bit，級間增益 8，1 bit 冗餘，數位端用標稱增益 8、不校正）；一階 error-feedback NS-SAR（8 bit、OSR 8，NTF = 1 − a·z⁻¹，a 就是 FIA 提供的殘值傳遞增益）。

另外推導並測試了弱反轉的閉式解：`G = 2(Cres/CL)·ln(1 + t/τ)`，τ = nUt·Cres/I0。增益只以對數形式依賴電流 I0（也就是 Vth、μ），這就是 FIA 比固定時間積分器對 PVT 不敏感的原因。

## 假設（全部是估計值，不是量測，也不是出自特定論文）
| 參數 | 預設 | 說明 |
|---|---|---|
| VDD | 0.9 V | 28 nm core（估計） |
| Vthn = \|Vthp\| | 0.30 V | LVT 估計（RVT 0.35 V 在 SS/−40 °C/0.81 V 幾乎關掉） |
| βn = βp | 4 mA/V² | PMOS 加寬配平（估計） |
| n / λ / γ | 1.3 / 0.15 V⁻¹ / 1.0 | 估計 |
| Cres / CL / Cpar | 500 fF / 100 fF 每邊 / 3% | 估計 |
| PVT 角 | Vth ±30 mV、β ±8%、−40/27/125 °C、VDD ±10%，共 45 角 | 估計 |
| 不匹配 | σVth 3 mV、σβ 1%（每顆） | Pelgrom 估計 |
| ADC 滿幅 | ±0.5 V 差動 | 估計 |

## 主要結果（本次執行的數字）
1. **偏壓與增益（fig1）**：TT 下每邊 gm(N+P) = 0.93 mS、電流 40 µA。Cres = 500 fF 時增益 1 ns 7.0、2 ns 11.4、10 ns 25.4；沒有 reservoir（理想電源）時 10 ns 為 55。Cres 越小越早飽和（150 fF：10 ns 只有 12）。增益 8 需要約 1.19 ns。
2. **共模（fig2）**：輸入共模偏移 100 mV，2 ns 後 FIA 輸出共模只動 5 mV（Cpar/Cres = 1%）、15 mV（3%）、49 mV（10%）、146 mV（30%）；同樣的反相器接固定電源則跑到 ±440 mV（撞軌）。**Reservoir 板對地寄生電容比例決定共模抑制**，佈局要讓它 ≲ 3%。
3. **PVT 增益分佈（fig3）**（相對標稱，半寬）：
   - FIA 固定時間：±62%（0.34–1.58×，最差角 SS/−40 °C/0.81 V 對 FF/−40 °C/0.99 V），主要來自 VDD（輸入共模 = VDD/2，偏壓跟著變）；
   - FIA reservoir-ratio：±29.5%（σ 12%）；
   - FIA + replica 定時（含不匹配）：±26%（σ 10.9%）；
   - FIA + replica（完全匹配）：±0.3%（σ 0.16%）；
   - NMOS DA 固定時間：±63%；CM-timed：±54%。NMOS DA 在這個尺寸下增益最高只到約 7.9（輸出共模空間限制，增益 ≈ (gm/I)·ΔVcm），所以 DA 調到 6。
   → **replica 定時本身能把 PVT 壓到 0.3%，但被 replica 的 offset/V_rep 限制**（3 mV/25 mV ≈ 12%）。replica 必須做 offset 消除（auto-zero 或斬波）才有意義。
4. **雜訊（fig4）**：模擬的積分雜訊與 `v²_in = 4kTγ/(G·CL)` 吻合（G = 7：模擬 152 µV、理論 154 µV）。也就是說**增益固定時，只有 CL 決定積分雜訊**。12-bit（1 Vpp 差動）量化雜訊 70 µV，若要放大器雜訊低於它，需要 G·CL ≳ 3.4 pF，例如 G = 8 時 CL ≈ 420 fF（是預設的 4 倍，電流也要跟著加大）。
5. **當殘值放大器（fig5 左）**：理想 SNDR 73.8 dB；不校正時增益誤差 0.2% → 72.6 dB，1% → 約 65 dB，10% → 46 dB。FIA 本身的非線性（小訊號增益 8.0，90 mV 輸入時 7.36）只掉 0.5 dB（73.4 dB）。**除了「完全匹配 replica」，沒有任何方案能在不校正下滿足 12 bit**：殘值放大器用途一定要背景增益校正。
6. **當 NS-SAR 積分器（fig5 右）**：積分器增益誤差 ±20% 只讓 in-band SQNR 從 65.3 dB 掉到 62.3–63.3 dB；−40% 掉到 59.8 dB。**NS-SAR 對 FIA 增益變化很寬容**，FIA 的 PVT 分佈（reservoir-ratio ±30%）在這裡可以接受。

**主要限制效應**：增益是「積分電荷 × gm/I ÷ CL」，偏壓由 VDD/2 − Vth 決定，因此 VDD 與 Vth 角讓固定時間增益差 ±60%；reservoir 自限把它降到 ±30%；剩下的要靠 replica（受 offset 限制）或數位校正。雜訊則由 G·CL 決定。

## 限制（沒有模擬的東西）
- EKV 簡化：無速度飽和、無 DIBL、無本體效應、無閘極電容與米勒回授、無電荷注入與時鐘饋通。
- 輸入用理想電壓源；實際前一級是取樣電容，輸入取樣 kT/C 沒算進去。
- replica 只模擬局部不匹配與輸入振幅差，沒有比較器延遲、replica 與主放大器之間的時間誤差、梯度。
- 溫度與 VDD 只影響元件；沒有 Cres/CL 電容的電壓係數。
- pipelined SAR 與 NS-SAR 是理想量化器的行為模型（無 DAC 失配、無比較器雜訊）。
- 雜訊為白雜訊，無 1/f（FIA 積分時間短，1/f 影響通常小，但 offset 會漂）。

## 往電晶體層級的下一步
1. 在 28 nm 以 Spectre 畫一顆 FIA（LVT、L 略大於最小），量 I-V 參數（Vth、β、λ）填回 `Tech`，重跑 PVT 掃描。
2. 先決定用途：若做 NS-SAR 積分器，reservoir-ratio 模式（±30%）就夠，重點在雜訊（CL）與共模（Cpar/Cres ≲ 3%）。若做 pipelined-SAR 殘值放大器，規劃背景增益校正，並把 replica offset 消除列入設計。
3. 規格起點（本模型估計）：增益 8、CL ≈ 400 fF（12-bit 雜訊）、Cres ≈ 5×CL、積分 1–2 ns、Cpar/Cres ≤ 3%。
4. 用 transient noise 驗證 `4kTγ/(G·CL)`，用 PSS/Monte Carlo 驗證增益分佈與 replica offset。
