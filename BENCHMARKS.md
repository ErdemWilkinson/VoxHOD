# Inviolus Edge AI — Tek Doğruluk Kaynağı (`BENCHMARKS.md`)

> **Son Doğrulama:** `2026-12-31 07:03` · **Kural:** Bu dosyadaki her sayı ham JSON/log ve gerçek `SHA256` özetlerinden gelir; doğrulanmamış veya ölçülmemiş her alan açıkça işaretlenmiştir.

---

## 1. Şampiyon & Aday Model Envanteri (`SHA256` + Boyut + ESP32-P4)

| Model | Rol / Durum | Boyut (`B`) | `SHA256` (İlk 16 Hane) | ESP32-P4 (`360 MHz`) | Tensor Arena | Ham Dosya |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **VoxHOD `Scout-Wide v2`** | Stage-1 Geniş-FOV (`1280→160`, ISP Aug) *(31 Ara)* | `76,472` (`74.7 KB`) | `1C3147825E57BC63` | `~158 ms` *(birebir `FN_HSD` grafı; doğrudan P4 flaş ölçümü AÇIK)* | `211.9 KB` | `D:\night_1231\scout_wide_v2\voxhod_qat_int8.tflite` |
| **VoxHOD `Verifier-75K`** | Stage-2 Uzman Doğrulayıcı (`480→160`, `FV_HSD` KD + ISP + Hard-Neg) *(31 Ara)* | `76,472` (`74.7 KB`) | `433597DC2BE4729A` | `~158 ms` *(birebir `FN_HSD` grafı; doğrudan P4 flaş ölçümü AÇIK)* | `211.9 KB` *(tek arena)* | `D:\night_1231\verifier_75k\voxhod_qat_int8.tflite` |
| **VoxHOD `FN_HSD`** | Eski Şampiyon (1-stage / baz) | `76,472` (`74.7 KB`) | `A1E9D9D8194CAA93` | **`157.98 ms`** *(ölçülü)* | **`211.9 KB`** | `voxocr\artifacts_FN_HSD_1124\voxhod_qat_int8.tflite` |
| **VoxHOD `FV_HSD`** | Öğretmen *(P4 `256 KB` arenaya sığmaz — yalnız GPU KD öğretmeni)* | `195,560` (`191.0 KB`) | `B308C5A8DE17FB66` | **`335.7 ms`** *(ölçülü)* | **`323.4 KB`** *(>256 KB!)* | `voxocr\artifacts_FV_HSD_1124\voxhod_qat_int8.tflite` |
| **PerchNet `v0.3-Nano`** | İniş Uygunluk Skoru (`VoxHOD` ile paylaşımlı `256 KB` arena) | `66,120` (`64.6 KB`) | `A4DEA8C4ECE3AF59` | **`383.94 ms`** (shared `1.79 Hz`) | **`215.8 KB`** | `PerchNet\models\perchnet_v03_nano_s101_int8.tflite` |
| **Flaneur v2 `Scout`** | Arama Rota Planlama — Determinist 2-Aşamalı Boustrophedon | `0 B` *(kural)* | — | `< 1 ms` | `0 KB` | `dron_sim\env_v2.py` (`%91.5 / %86.3`, `crash=0`) |
| **Flaneur v2 `Nano` (PPO)** | Ağaç-Arası RL *(DONDURULDU — reward hacking `crash=2.9–4.1`)* | `61,560` (`60.1 KB`) | `00874E8AC21962BC` | *P4 ölçümü AÇIK* | — | `D:\night_1229\flaneur_v2_nano\flaneur_v2_nano_c60_int8.tflite` |
| **InviolusOCR `v3.1-Small + ILX1`** | Gömülü Türkçe OCR *(Donduruldu — `v3.2` reddedildi)* | `236.3 KB` + `875 KB` XIP | *(repo `9d319f7`)* | **`163.70 ms`** (`6.11 FPS`, **`n=4`** — `n>=50` AÇIK) | `0 B` lexicon heap | `ocr` repo (`TS-TR %61.26`, `Donut %40.54`) |
| **DictarisASR** | **KALICI İPTAL** (`WER %87.2–93.4`, `0` gerçek I2S fısıltı kaydı) | — | — | — | — | İptal |

---

## 2. VoxSAR 2-Aşamalı Kıyaslama (`292` Unseen 12 MP: `101` HERIDAL `test_*` + `191` Serbia, `337` İnsan)

> **Kaynak:** `D:\night_1231\final_211kb_292_report.json` · **Not:** `292` unseen sete 4 kez bakıldı — artık **KESİNLİKLE MÜHÜRLÜDÜR** (yeni eşik/model seçiminde kullanılmaz).

| Mimari | P4 Arena | P4 Hız (`sn/foto`) | Recall (`TP/337`) | FA / Foto (`FP`) | Toplam Tarama | Durum |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1stage_640 (FN_HSD)` | `211.9 KB` | `7.57 s` (`1.00×`) | `%66.47` (`224`) | `3.086` (`901`) | `13,984` | Eski tek-aşama baz |
| `2stage Eski (29 Ara · FN→FN)` | `211.9 KB` | `2.69 s` (`2.81×`) | `%43.92` (`148`) | `1.438` (`420`) | `4,978` | Düşük recall (`-22.5p`) |
| `Scout-Wide v1 → FV_HSD (30 Ara)` | `323.4 KB` *(TAŞAR!)* | `8.92 s` (`0.85×`) | `%73.00` (`246`) | `3.079` (`899`) | `9,611` | **P4'e sığmaz + `%18` yavaş** |
| **`211.9 KB Tek-Arena (31 Ara · Scout-v2 → Verifier-75K)`** | **`211.9 KB` *(SIĞAR)*** | **`3.01 s` (`2.51×`)** | **`%62.61` (`211`)** | **`1.089` (`318`)** | **`5,563`** | **Orijinal kapı PASS (`>=%60, <=1.5, <=6k`); sert `%65` kapısına `2.39p`** |

- **Val-Dondurulmuş Ayar (`HERIDAL val 155`):** `nms=global`, `max_k=10`, `t1=0.22`, `fusion=s1^0.3 * s2^0.7`, `thr=0.45`.
- **Boş Arazi (`191` Unseen Serbia):** FA = **`1.188` / foto**, ortalama P4 hızı = **`2.97 sn/foto`**, reddedilen FP = **`1,530`**.

---

## 3. Cross-Domain (`SARD test`) & Sentetik Ucuz ESP32 Kamera ISP Sağlamlık Testi

> **Kaynak:** `D:\night_1231\crossdomain_isp_bench.json` · **Set:** `1,200` `sard_tiles/test.npz` (`1,108` insan) + `600` `karst_neg/neg.npz`.
> **Sentetik ESP32-ISP Bozulması:** `BoxBlur(0.6) + RadialVignette(0.25) + LowDR(0.06..0.92) + JPEG(Q=45)`.
> **Dürüst Metodoloji Notu:** `Verifier_75K` eğitim setinde `2,400` `sard_tiles/train.npz` örneği yer aldı (`test.npz` ayrık test split'idir); `FN_HSD` ve `FV_HSD` yalnız HERIDAL üzerinde eğitilmişti.

| Model | SARD Clean `@0.35` F1 (Rec) | SARD **ESP32-ISP** `@0.35` F1 (Rec) | `karst_neg` `@0.65` Clean FP | `karst_neg` `@0.65` **ESP32-ISP** FP |
| :--- | :---: | :---: | :---: | :---: |
| `FN_HSD_75K` (eski) | `0.6341` (`%50.36`) | `0.4920` (`%34.48`) | `%4.67` | `%2.50` |
| `FV_HSD_191K` (`2.5×` ağır) | `0.6204` (`%48.01`) | `0.4246` (`%28.07`) | `%3.50` | `%3.00` |
| `ScoutWide_v2_75K` *(31 Ara)* | `0.6988` (`%64.71`) | `0.5527` (`%43.32`) | `%3.83` | `%1.33` |
| **`Verifier_75K` *(31 Ara)*** | **`0.8012` (`%73.47`)** | **`0.6767` (`%55.05`)** | **`%1.17`** | **`%0.67`** |

---

## 4. Dürüst Açık Kalemler (Veto Kapıları — Henüz Kapanmayanlar)

1. **ESP32-P4 (`COM3`) Fiziksel Ölçüm:** `2026-12-31 07:01` itibarıyla `COM3` takılı değil. `Scout-Wide v2` + `Verifier-75K` ardışık gerçek P4 bit-parity/ms ölçümü ve `InviolusOCR n>=50` UART logu gündüz kart takılınca alınacak.
2. **HF WASM Space E2E Doğrulama:** `https://inviolus-{inviolusocr,perchnet,voxhod}-demo.hf.space` HEAD isteği `HTTP 404` döndü (URL/subdomain veya Space uyku durumu gündüz gerçek Chrome'da kontrol edilip düzeltilmeli).
3. **Gerçek Kamera Sensörü (TRL 5–6):** Tüm testler statik 12 MP DSLR + sentetik ESP32-ISP bozulması üzerindedir; gerçek ucuz kamera modülünden dış mekânda `30+` ham kare henüz çekilmedi.
4. **Ticarileşme (BİGG Çarpanı):** AFAD / AKUT / yerli İHA üreticileriyle `0` görüşme / `0` LOI.
