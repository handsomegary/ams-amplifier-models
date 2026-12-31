# 反相器式類比電路：反相器 OTA 在 SC 積分器與 Delta-Sigma 調變器中的行為模型

## 目的
在畫電晶體前，先量化「拿 CMOS 反相器當 OTA」會被什麼限制：有限增益、增益與 offset 隨 VDD 變化、偽差動（pseudo-differential）結構的共模問題、電源漣波，以及它的雜訊效率優勢。並把這些效應換算成一階/二階 DT Delta-Sigma 調變器的 SNDR，和理想 OTA 比較，得到規格目標（需要多少增益、要不要 auto-zero / CDS、要不要 CMFB）。

## 怎麼跑
```bash
cd inverter_ota_dsm
python3 -m unittest discover -s tests   # 12 個檢查，約 5 秒
python3 sweeps.py                        # results.json + fig1..fig6，約 30 秒
```

## 模型
1. **反相器 DC 轉移**：簡化 EKV（弱到強反轉）＋ 通道長度調變 λ ＋ DIBL（Vth 隨 Vds 下降 η·Vds），以二分法解 KCL。萃取 trip point VM、小訊號增益 A0、輸出擺幅、靜態電流 Iq、gm(N+P)。
2. **平滑放大器模型**：`vo − VM = Vh·tanh(−A(vx − VM)/Vh)`；A = A0（單一反相器）或 A0²（兩級串接，`two_stage`）；Vh 取在實際轉移增益降到 A0/2 的位置。
3. **SC 積分器**：每個時脈週期在虛地節點做電荷守恆（對靜態放大器是精確解，Newton 求解），三種重置方式：
   - `none`：輸入電容在取樣相重置到固定 Vcm,ref = 0.45 V；
   - `offset`：重置到反相器自己的 trip point（只消除 offset 與慢速電源變化）；
   - `cds`：理想 correlated double sampling（把前一週期的虛地電壓存起來，連有限增益誤差也消掉；是上限，偏樂觀）。
   另有不完全線性沉降（τ = C_Leff/(β·gm)）、取樣熱雜訊（積分器 1 的 kT/C 與 OTA 雜訊）。
4. **偽差動 DSM**：兩個單端半電路，1-bit 量化器；二階為 CIFB 結構（a1 = 0.25、a2 = 0.5、b2 = 2·a1，NTF = (1−z⁻¹)²）；可選 SC CMFB（每週期修正 50% 共模誤差）、VDD 漣波、兩半邊 Vth 失配、輸入共模偏移。
5. **雜訊效率**：同電流下，偽差動反相器對（每個反相器 gm = gmn+gmp）與 5 顆電晶體差動對 OTA（含負載鏡雜訊）的輸入參考熱雜訊。

## 假設（全部是估計值，不是量測，也不是出自特定論文）
| 參數 | 預設 | 說明 |
|---|---|---|
| VDD | 0.9 V（掃 0.7–1.1 V） | 28 nm core（估計） |
| Vthn = \|Vthp\| | 0.30 V | LVT 估計 |
| βn = βp | 2 mA/V² | 估計 |
| n / λ / η / γ | 1.3 / 0.2 V⁻¹ / 0.02 / 1.0 | L ≈ 3–4 倍最小長度的估計 |
| Vcm,ref | 0.45 V（固定，不隨 VDD） | 估計 |
| fs / OSR | 10 MHz / 128 | 感測器/音訊等級調變器（估計） |
| Vref（差動） | 0.4 V；輸入 −6 dBFS | 估計 |
| Cs1 / Ci1 / Cs2 / Ci2 | 2 / 8 / 0.5 / 1 pF；Cp = 10% Ci；負載 0.5 pF | 估計 |
| 模擬長度 | 16384 點，每個設定取 3 個訊號頻率的平均 SNDR | — |

## 主要結果（本次執行的數字）
1. **反相器本身（fig1）**：0.9 V 時 A0 = 27.3（28.7 dB）、VM = 0.45 V、Vh = 0.41 V、Iq = 22.8 µA、gm = 0.51 mS。A0 從 0.7 V 的 30.2 dB 降到 1.1 V 的 27.1 dB（約 −8 dB/V；越低電壓越接近弱反轉，gm/I 越高）。**VM 隨 VDD 以 0.5 V/V 移動**：VDD 偏 ±0.2 V 時，對固定 0.45 V 參考有 ±100 mV 的 offset。電流則從 5.4 µA（0.7 V）變到 58.8 µA（1.1 V）。
2. **SNDR vs OTA 增益（fig2，無雜訊，二階 1-bit，OSR 128）**：理想 OTA 83.4 dB。不做 auto-zero 時：A = 5 → 54.5 dB、10 → 66.2、20 → 73.2、30 → 77.4、50 → 82.3、≥100 → 約 85 dB。所以**單一反相器（A ≈ 27）會掉約 7 dB，A ≥ 100（兩級）才回到理想**。理想 CDS 在 A ≥ 5 都約 84–86 dB（是上限）。一階：理想 55.6 dB，A = 5 時 47.8 dB。（1-bit 模擬比線性公式 94.2 dB 低約 10 dB，是 1-bit 量化器的常見現象。）
3. **SNDR vs VDD（fig3）**：
   - 單一反相器 + offset auto-zero + CMFB：0.7–1.1 V 間 75.1–78.1 dB（被有限增益限制，但對 VDD 不敏感）；
   - 兩級 + offset auto-zero + CMFB：83.0–85.9 dB；
   - 單一反相器、無 AZ、無 CMFB：0.9 V 時 76.9 dB，0.85/0.95 V 就掉到 45–46 dB，0.7 V 只剩 4 dB（VM 漂移造成的共模電荷一直被積分，輸出撞軌）；
   - 加上熱雜訊（Cs1 = 2 pF）：79.5–80.5 dB，與解析預測 80.6 dB 一致 → 這組電容下是 kT/C 限制。
4. **共模（fig4）**：沒有 CMFB 時，輸入共模只偏 ±10 mV，積分器輸出共模就在約 50 個週期內跑到 +250 mV，SNDR 從 85 dB 掉到 53 dB；有 SC CMFB 時維持 85.8–86.2 dB。**偽差動反相器一定要有 CMFB**。
5. **電源漣波（fig5）**：10 mV、頻帶內的 VDD 漣波，兩級、無 AZ：兩半邊無失配時 spur −97.7 dBc，ΔVth = 5 mV 時 −86.6 dBc，20 mV 時 −73.9 dBc（等效 PSRR 約 48 dB）；加 offset auto-zero 後分別為 −95.4 / −95.1 / −92.6 dBc（約 66 dB）。偽差動的 PSRR 靠兩半邊匹配；auto-zero 對慢速漣波幫助很大。
6. **雜訊效率（fig6）**：同為約 22 µA 總電流，反相器對 10.3 nV/√Hz，差動對 OTA 17.8 nV/√Hz（功率差 4.8 dB = 3 倍；這個倍數在模型裡是結構決定的：電流被 NMOS 和 PMOS 共用使 gm 加倍，且沒有負載鏡雜訊）。

**主要限制效應**：單一反相器增益只有約 27–30，二階 OSR 128 會掉約 7 dB；以及偽差動結構的共模：VM 跟著 VDD/2 跑（0.5 V/V），沒有 offset auto-zero 和 CMFB 時，VDD 只要偏 50 mV 調變器就壞掉。

## 限制（沒有模擬的東西）
- 放大器是靜態 tanh 加一階線性沉降：沒有 slew、沒有反相器的 class-AB 大訊號動態、沒有非主極點。
- `cds` 模式是理想上限；真實 CDS（例如額外取樣電容、時脈相位）只能部分消除有限增益誤差。`offset` 模式只消除 trip point offset。
- CMFB 是理想的「每週期修正一定比例」，沒有它自己的電路與雜訊。
- 沒有 1/f 雜訊、開關電荷注入、時脈饋通、電容失配、DAC 非理想、比較器 offset/遲滯、溫度與製程角。
- 反相器 PMOS/NMOS 尺寸假設完全配平；失配只放在 n 半邊的 NMOS Vth。

## 往電晶體層級的下一步
1. Spectre 量 28 nm 反相器在 L = 2–4×Lmin 的 A0、VM(VDD)、Iq、gm，代回 `InvTech` 重跑。
2. 依結果選架構：若要 > 80 dB，OTA 用兩級反相器（或 cascode 反相器，A ≥ 100），加 offset auto-zero 與 SC CMFB；若接受約 76 dB，單一反相器 + auto-zero + CMFB 即可。
3. 規格起點（本模型估計）：OTA 增益 ≥ 40 dB、CMFB 修正 ≥ 每週期 30–50%、兩半邊 Vth 失配 < 5 mV（PSRR）、Cs1 ≈ 2 pF（約 80 dB 熱雜訊限）。
4. 先做單一 SC 積分器的 transient 與 PSS/Pnoise，對照 `integrator_pole_linear` 和 fig2，再組成完整二階調變器做 transient noise。
