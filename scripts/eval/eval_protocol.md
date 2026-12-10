# Giao thức đánh giá cuối — EdgeChain-RL (đồ án)

Viết và lưu TRƯỚC mọi lần huấn luyện/đánh giá mới. Sau khi lưu, không thay đổi giá trị mặc định, kịch bản,
baseline hay cấu hình PPO. Mọi sai lệch (nếu có) được ghi ở eval_notes.md, mục "Sai lệch so với giao thức".

## 0. Lý do
Nhánh phát triển (System) công bố hai điểm yếu: (i) seed đánh giá 0–4 đã được nhìn thấy khi thiết kế RL (vòng 1–4);
(ii) mô hình cuối chỉ dựa trên một seed huấn luyện. Giao thức này khắc phục bằng: thiết kế PPO đông cứng, huấn luyện lại
với 3 seed mới, đánh giá trên 20 seed kiểm tra chưa từng dùng, không chọn gì trên dữ liệu kiểm tra.

## 1. Phần mềm và cấu hình
* Repo `edgechain_rl` (artifact v2ecc08a8), không sửa mã nguồn của gói. Kịch bản S1–S5 = `configs/S*.yaml`
  với mặc định trong `config/schema.py` (N = 40, K = 4, m = 4, m_fl = 4, b = 200, W = 100 Mb/s, R_node = 20 Mb/s,
  T_R = 20, horizon 600 slot, pool node cố định topology_seed = 7).
* Chạy bộ kiểm thử một lần trước khi đánh giá; ghi kết quả.

## 2. PPO — thiết kế vòng 4, đông cứng
* MaskablePPO (sb3-contrib), MultiDiscrete [6,6,6,3,15,2] (rl.hold_action = true), đặc trưng nhu cầu, VecNormalize
  (obs + reward), KHÔNG đặc trưng xu hướng (rl.obs_trend = false), KHÔNG shaping (rl.shaping = false),
  rl.action_mode = absolute. Siêu tham số: lr 3e-4, n_steps 400, batch 800, n_epochs 10, γ = 0.98, λ_GAE 0.95,
  ent_coef 0.01, clip 0.2, net [128,128]. 400 000 bước, 8 SubprocVecEnv, horizon huấn luyện 400, cấu hình gốc
  `train_random` + ngẫu nhiên hóa kịch bản (`rl/scenarios.py`).
  (Ghi chú: mặc định hiện tại của repo có obs_trend = shaping = true từ vòng 6; ở đây được ghi đè về hành vi của
  vòng 4. train_meta.json của mô hình vòng 4 không ghi ba khóa obs_trend, shaping, action_mode (nhiều khả năng vì các
  tùy chọn này chưa tồn tại khi huấn luyện vòng 4); các giá trị false, false, absolute là suy luận từ hành vi của mã trước khi có các tùy chọn
  đó, không phải giá trị đọc trực tiếp từ tệp.)
* Seed huấn luyện: 1, 2, 3 (mới; mô hình gốc dùng seed 0). Seed episode huấn luyện được sinh trong [10^6, 2·10^6) —
  tách biệt seed kiểm tra.
* Dùng mô hình cuối (400k bước) của mỗi seed. Không chọn checkpoint, không chọn seed huấn luyện. Checkpoint mỗi
  50k bước chỉ để vẽ/khôi phục.
* Báo cáo: PPO (trung bình 3 tác tử theo từng seed kiểm tra — điểm cuối chính) và từng tác tử PPO-s1/s2/s3.

## 3. Chính sách so sánh
PPO, DQN (mô hình phụ có sẵn `models/dqn/dqn_final.zip`, 400k bước, seed huấn luyện 0 — không huấn luyện lại),
RANDOM, FIXED, GREEDY, LYAPUNOV (tham khảo) — đúng như cài đặt trong repo, không chỉnh.

## 4. Thí nghiệm chính
* Seed kiểm tra: 1000–1019 (20 seed, chưa từng dùng). Kịch bản S1–S5 ở mặc định.
* Điểm cuối chính: `total_reward` (tổng phần thưởng chuẩn hóa của episode 600 slot).
* Thống kê: trung bình ± CI 95% (phân phối t, n = 20). So sánh ghép cặp PPO(trung bình 3 tác tử) − X theo seed:
  chênh lệch trung bình, CI 95%, %, số seed thắng; kiểm định Wilcoxon signed-rank hai phía; hiệu chỉnh Holm trên
  5 kịch bản (một họ cho mỗi baseline). Bổ sung (mô tả): cùng kiểm định cho từng tác tử PPO-s1/s2/s3 vs FIXED.
* Chỉ số phụ (mô tả, trung bình ± CI): tx finalize, mẫu train, round FL thành công, tỉ lệ client hoàn thành round,
  số lần tổng hợp, suy luận đúng hạn theo ưu tiên và tỉ lệ trễ hạn, độ trễ finalize / admission / suy luận theo ưu
  tiên, mức sử dụng CPU theo vai trò (V/L/I), băng thông theo mục đích (consensus/upload/suy luận), tx và mẫu hết
  hạn, số lần chuyển vai trò, accuracy ước lượng (chỉ đánh giá), total_utility.
* Chuỗi thời gian: S4 seed 1000 cho PPO-s1 và FIXED (hình bùng nổ suy luận).

## 5. Thí nghiệm mở rộng (10 seed kiểm tra 1000–1009; PPO huấn luyện ở K = 4, m = 4 → nhãn "tổng quát hóa")
(a) Số shard K ∈ {1,2,3,4,6,8}, m = 4, tốc độ đến tuyệt đối cố định: 807.379 tx/s (= S1, ρ = 0.7 tại mặc định) và
    1153.398 tx/s (= θ_nom mặc định, ρ = 1.0); FIXED và PPO-s1/s2/s3.
(b) Kích thước ủy ban m ∈ {4,7,10} trên lưới K mà C15 (K·m + m_fl < N) cho phép (m = 7: K ≤ 4; m = 10: K ≤ 3);
    cùng tốc độ 807.379 tx/s; hình chính ở K = 3 (K lớn nhất có đủ 3 mức m). Chính sách chọn ủy ban VRF vs low_cpu
    tại K = 4, m ∈ {4,7}. FIXED và PPO-s1/s2/s3.
(c) Lược đồ chữ ký ECDSA-P256, Falcon-512, ML-DSA-44, SLH-DSA-SHA2-128f, SLH-DSA-SHA2-128s; S1 với cùng tốc độ
    tuyệt đối 807.379 tx/s; FIXED và PPO-s1/s2/s3. Chỉ số: tỉ phần băng thông consensus, tx finalize, total_utility
    (phần thưởng chuẩn hóa phụ thuộc lược đồ nên so sánh giữa lược đồ dùng total_utility).
(d) Tải ρ ∈ {0.5,0.7,0.9,1.1,1.3} (workload.load, Poisson như S1): PPO-s1/s2/s3, FIXED, GREEDY, RANDOM và tham chiếu
    FIXED-0.7 (phân bổ của FIXED tính tại ρ = 0.7 rồi giữ nguyên — triển khai tĩnh không biết tải thực; định nghĩa
    trước khi chạy, không thay FIXED).

## 6. Toàn vẹn sổ cái
S1–S5 × {PPO-s1, FIXED} × seed {1000, 1001} chạy với ledger = true, lưu vào kho SQLite; mỗi lần chạy kiểm tra bằng
CLI `verify-ledger --run-id … --tamper-demo`, cộng thêm thử giả mạo theo chương trình (sửa header, sửa thân block,
đổi thứ tự block, sửa bản ghi FL chain) — báo cáo số block, số chuỗi đã kiểm, số lần phát hiện.

## 7. Ngân sách và báo cáo
~6 h tính toán trên máy cục bộ 8 lõi. Nếu thiếu, giảm seed mở rộng xuống 5, giữ 20 seed chính và 3 seed huấn luyện.
Báo cáo đúng như đo, kể cả khi PPO hòa/thua FIXED.

---

## Phụ lục E (bổ sung sau kết quả chính — THĂM DÒ / exploratory, post-hoc)

Viết và lưu TRƯỚC khi chạy E1, E2. Kết quả chính (mục 1–7) giữ nguyên là kết quả chính. Không huấn luyện lại hay sửa
PPO (dùng 3 tác tử đã đông cứng PPO-s1/s2/s3), không sửa thuật toán FIXED (`nominal_split`). Mọi bảng/hình/ghi chú của
phụ lục này được gắn nhãn "thăm dò".

### E1. Độ nhạy của FIXED với mô hình chi phí ước lượng sai
* FIXED-mis: cùng thuật toán `nominal_split`, nhưng đầu vào danh định được tính từ chi phí ước lượng sai; sau đó áp
  dụng phân bổ tĩnh đó trong môi trường THẬT. Hệ số nhân sai số trên: c^V (verify) → F_V; c^L (train) → F_L;
  c^I (suy luận) → F_I; băng thông hiệu dụng W (và b^I) → ω^I = ρ_I·b^I/W; kích thước tx PQC / byte consensus → θ_cons.
  Tốc độ đến tx giả định đo được chính xác (giữ λ thật). Ghi chú: FIXED không dùng θ_cons (consensus nhận phần băng
  thông còn lại) nên về cấu trúc không phụ thuộc sai số kích thước tx; vẫn chạy để xác nhận.
* Lưới: (i) từng tham số một, hệ số ∈ {0.6, 0.8, 1.2, 1.4}; (ii) sai số đồng thời: với mức e ∈ {0.2, 0.4}, 20 lần
  rút, mỗi tham số nhân hệ số ~ U(1−e, 1+e) độc lập (rng seed 2027); (iii) hệ số 1.0 (FIXED chính xác) làm mốc.
* Kịch bản S1–S4 mặc định, seed kiểm tra 1000–1009. PPO = trung bình 3 tác tử (từ thí nghiệm chính, cùng seed).
* Báo cáo: phần thưởng FIXED-mis so với FIXED chính xác (%), so với PPO; mức sai số mà FIXED-mis xuống dưới PPO
  (trung bình 10 seed); tỉ lệ lần rút đồng thời mà FIXED-mis < PPO.

### E2. Kịch bản S6 — năng lực không dừng
* Tải như S1 (Poisson, ρ = 0.7, ML-DSA-44). Thêm:
  - Sự cố node: mỗi node làm việc (không thuộc ủy ban) hỏng độc lập với xác suất 0.002 mỗi slot; sửa xong sau
    thời gian nguyên ~ U{40,…,60} slot (TB 50). Node hỏng bị loại khỏi điều phối (bộ điều phối biết node sống/chết;
    hiện thực: đánh dấu node như ngoài pool làm việc). Node đang thuộc ủy ban không bị hỏng (giả định ủy ban có
    node dự phòng); nếu node đang hỏng được xoay vào ủy ban thì coi như đã được thay thế.
  - Suy giảm backhaul: W giảm còn 60% trong 100 slot liên tiếp, slot bắt đầu ~ U{100,…,400}.
  - Lịch sự cố và suy giảm sinh trước từ seed (SeedSequence [seed, 606] và [seed, 707]) — giống nhau cho mọi chính
    sách (số ngẫu nhiên chung). Các lần node chuyển sang/ra trạng thái hỏng được bộ mô phỏng đếm là đổi vai trò cho
    mọi chính sách như nhau; số lần này được báo cáo riêng.
* Chính sách: PPO-s1/s2/s3 (TB = PPO), FIXED, GREEDY, LYAPUNOV, RANDOM. Seed 1000–1019.
* Chỉ số như thí nghiệm chính; Wilcoxon ghép cặp PPO vs từng baseline, Holm trên 4 so sánh. Thêm: mức giảm ghép cặp
  S6 so với S1 (cùng seed, cùng tải) cho từng chính sách.
