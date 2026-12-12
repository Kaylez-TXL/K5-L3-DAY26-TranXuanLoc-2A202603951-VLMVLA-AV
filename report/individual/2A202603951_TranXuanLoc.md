# Báo cáo Day 26 · Lái xe hai hệ có người giám sát · Nhánh AV

- Họ tên — Trần Xuân Lộc
- MSSV — 2A202603951
- Repo — [K5-L3-DAY26-TranXuanLoc-2A202603951-VLMVLA-AV](https://github.com/Kaylez-TXL/K5-L3-DAY26-TranXuanLoc-2A202603951-VLMVLA-AV)

Toàn bộ kết quả dưới đây là **mô phỏng** trên `drive_course` của AI20K-AV-SIM, bước 0,05 s, với 5 seed tuning và 5 seed eval sinh từ MSSV. Kết quả chính và bonus do `run_all.py all --mssv 2A202603951 --fallback --bonus` sinh ra. [JSON kết quả](../../src/av/results.json) · [Nhật ký chạy](../../src/av/results/runs.csv).

Kết quả của cả sáu nhóm thí nghiệm dùng cùng mã nguồn có `solution_sha` là `d2d309e63496`. Phiên chạy dùng Python 3.13.17 và NumPy 2.5.5. Sau khi cài `requirements.txt`, chạy `python verify.py --rerun` từ `src/av` để đối chiếu seed theo MSSV, dự đoán, các tệp kết quả và số trích trong báo cáo. Lệnh này chạy lại mô phỏng để kiểm tra kết quả đã lưu. [Bộ kiểm AV](../../src/av/verify.py) · [Các tệp CSV](../../src/av/results/).

Ở mỗi bước mô phỏng, `run_episode` kiểm đề xuất mới qua cổng bất định và guard, rồi kiểm lại kế hoạch đang chạy bằng quan sát hiện tại. Nếu đề xuất mới bị chặn, `resume` có thể quay về kế hoạch đã chạy trước đó. Nếu chính kế hoạch đang chạy bị guard chặn, kế hoạch đó bị loại. Sự phân biệt này quan trọng khi đọc TN E vì `resume` chỉ có thể lặp lại kế hoạch cũ trong trường hợp kế hoạch được lưu. [Mã vòng kín và hand-back](../../src/av/av_lab/solution.py).

## 0. Dự đoán so với kết quả

| TN | Dự đoán ghi trước khi chạy | Kết quả đo và giải thích |
|---|---|---|
| A | Với guard mặc định trên seed tuning, hạ τ từ ∞ xuống 0,2 sẽ tăng takeover mỗi lượt vì nhiều nhóm phiếu bị chặn. AUROC của unsure sẽ cao hơn confident vì confident chọn cùng một đáp án sai. | Đúng. Takeover/lần tăng 5,6 → 9,2. AUROC là 0,873 với `unsure` và 0,323 với `confident`. Cổng đo bất đồng của phiếu, còn nhóm confident đồng thuận dù chọn sai. |
| B | Khi τ tắt trên seed tuning, guard làn sẽ giảm số lượt va chạm so với chỉ kiểm hợp đồng vì nó loại đổi làn thiếu khoảng trống. Bổ sung TTC 3 giây có thể giảm thêm va chạm với xe trước nhưng tăng takeover mỗi lượt. | Đúng phần đầu. Va chạm giảm 1/5 → 0/5 từ `contract` sang `lane`. Thêm TTC 3 s vẫn có 0/5 va chạm, và takeover/lần giảm 6,2 → 5,6. Kiểm TTC có thể chuyển quyền sớm hơn trong một cảnh, làm đổi quỹ đạo và chuỗi đề xuất ở những bước sau. Số takeover vì thế không tăng theo số điều kiện guard. |
| C | Với τ bằng 0,4, cổng tuổi 1,5 giây sẽ bắt đầu làm tăng tỷ lệ thời gian expert cầm lái ở độ trễ 1 giây, vì đề xuất đang chạy còn phải chờ đề xuất kế tiếp. Ở 2 giây hiệu ứng sẽ mạnh hơn vì đề xuất đã quá tuổi ngay lúc về. | Đúng trên cả hai split. Trên eval, mức trễ đầu tiên có thay đổi là 1 s, với tỷ lệ khung human tăng 25,16% → 82,76% khi bật cổng. Ở 2 s, tỷ lệ tăng 24,44% → 96,48%. |
| E | Trên eval ở τ bằng 0,4 và takeover ép 2 giây, replan sẽ giảm số lần reject sau hand-back so với resume ở lúc bận, vì xe cắt làn làm kế hoạch lưu trước takeover dễ mất hiệu lực. Chênh lệch lúc vắng sẽ nhỏ hơn. | Đúng về chiều thay đổi lúc bận, sai về chênh lệch lúc vắng. Reject/lần giảm 6,4 → 2,4 lúc bận và 7,0 → 2,2 lúc vắng. Giữ kế hoạch cũ trong 2 s đủ làm quá ngưỡng tuổi 1,5 s kể cả lúc vắng. |

## 1. Độ bất định và thiết kế guard (TN A, B)

Seed tuning. Mỗi ô ghi **tới đích / va chạm** trên 5 lượt, sau đó là **takeover/lần**. Độ trễ đặt 0,5 s và hand-back dùng `replan` cho cả hai TN.

| τ (guard mặc định) | ∞ (tắt) | 0,6 | 0,4 | 0,2 |
|---|---:|---:|---:|---:|
| TN A | 5 / 0 · 5,6 | 5 / 0 · 5,6 | 4 / 1 · 5,2 | 4 / 0 · 9,2 |

| Guard (τ = ∞, cổng tuổi tắt) | none | contract | lane | lane_ttc1.5 | lane_ttc3 | lane_ttc4.5 |
|---|---:|---:|---:|---:|---:|---:|
| TN B | 4 / 1 · 0,0 | 4 / 1 · 1,8 | 5 / 0 · 6,2 | 5 / 0 · 6,2 | 5 / 0 · 5,6 | 5 / 0 · 6,2 |

- τ được chọn là **0,6** theo `choose` trên tuning. Cấu hình này hòa τ = ∞ về tới đích, va chạm và takeover/lần, rồi được chọn vì giá trị τ nhỏ hơn. Trên 5 seed eval với guard mặc định, tới đích 4/5, va chạm 1/5, timeout 0/5, takeover/lần 6,6.
- Guard được chọn là **lane_ttc3** theo `choose` trên tuning vì có 5/5 tới đích, 0/5 va chạm và ít takeover nhất trong nhóm có cùng kết quả đó. Trên 5 seed eval với τ tắt và cổng tuổi tắt, tới đích 4/5, va chạm 1/5, timeout 0/5, takeover/lần 6,6.
- Hai cấu hình được chọn có cùng 6,6 takeover/lần trên eval, nhưng cách can thiệp khác nhau. TN A với τ = 0,6 và guard mặc định có 0,6 takeover do bất định và 6,0 do guard mỗi lượt. TN B với `lane_ttc3` và τ tắt có cả 6,6 takeover/lần do guard. Tổng lượt can thiệp giống nhau có thể che khuất vai trò của từng cổng.
- Với guard mặc định và cổng τ tắt trên tuning, `tau.info` ghi 437 đề xuất. AUROC chung là **0,616**, nhóm `unsure` là **0,873** (44 mẫu lỗi) và nhóm `confident` là **0,323** (38 mẫu lỗi). Đề xuất confident có năm phiếu cùng đáp án nên u = 0, trong khi ngay cả một đề xuất đúng cũng có thể có phiếu thiểu số và u > 0. Với guard mặc định trên tuning, hạ τ từ ∞ xuống 0,2 làm takeover do bất định tăng từ 0,0 lên 4,2 lần/lượt. Va chạm giữ ở 0/5 và timeout tăng từ 0/5 lên 1/5.
- Guard làn có thể chặn lỗi `confident` khi làn đích không tồn tại hoặc có xe. Guard kết hợp TTC còn có thể chặn đề xuất hướng xe tới khoảng hở phía trước quá ngắn. Kiểm tra chẩn đoán trên cùng tuning, τ = ∞, độ trễ 0,5 s và `replan` ghi nhận `lane` từ chối 14/46 đề xuất confident ngay lúc về (10 `no_lane`, 4 `lane_occupied`), còn `lane_ttc3` từ chối 13/38 (6 `no_lane`, 7 `lane_occupied`, 1 `ttc`, một đề xuất có thể có nhiều lý do). `contract` từ chối 0/45 lỗi confident lúc về vì các đề xuất sai nội dung này vẫn có thể đúng kiểu. Mẫu đến thay đổi theo diễn tiến từng lượt, nên các tỷ lệ này mô tả từng thiết kế trên chính các lượt của nó.

Chẩn đoán bổ sung dùng Python từ `src/av` với `python -`. Gọi `run_episode(make_episode(seed), math.inf, check=record)` trên `seeds_for("2A202603951")["tuning"]` cho từng cấu hình trong `GUARDS`. Hàm `record(case)` trả nguyên kết quả của `make_check(settings)(case)` và lưu danh sách lý do của lần kiểm đầu tiên ở mỗi `case["t"]`. Sau lượt chạy, ghép lý do với log đề xuất theo thời điểm đến, rồi đếm các dòng `fault=True`, `kind="confident"`, `adopted=False` và có lý do. Nhãn lỗi chỉ dùng sau khi chạy để phân tích.

## 2. Độ trễ và cổng tuổi quan sát (TN C)

Mỗi ô ghi **tới đích / va chạm / timeout** trên 5 lượt, rồi **takeover/lần**. τ = 0,4, hand-back `replan` và phần guard làn/TTC như mặc định ở cả hai chế độ. Cổng tuổi bật tại ngưỡng 1,5 s.

| Độ trễ | Tuning, cổng tắt | Tuning, cổng bật | Eval, cổng tắt | Eval, cổng bật |
|---|---:|---:|---:|---:|
| 0,25 s | 5 / 0 / 0 · 7,2 | 5 / 0 / 0 · 7,2 | 5 / 0 / 0 · 7,8 | 5 / 0 / 0 · 7,8 |
| 0,5 s | 4 / 1 / 0 · 5,2 | 4 / 1 / 0 · 5,2 | 4 / 1 / 0 · 7,0 | 4 / 1 / 0 · 7,0 |
| 1 s | 5 / 0 / 0 · 5,0 | 4 / 1 / 0 · 13,4 | 5 / 0 / 0 · 3,8 | 3 / 1 / 1 · 14,8 |
| 2 s | 3 / 1 / 1 · 2,8 | 5 / 0 / 0 · 1,0 | 4 / 1 / 0 · 2,6 | 5 / 0 / 0 · 1,0 |

| Độ trễ | Tuning, tỷ lệ khung human tắt → bật | Tuning, thời gian tới đích tắt → bật | Eval, tỷ lệ khung human tắt → bật | Eval, thời gian tới đích tắt → bật |
|---|---:|---:|---:|---:|
| 0,25 s | 33,99% → 33,99% | 50,66 → 50,66 s | 39,85% → 39,85% | 50,75 → 50,75 s |
| 0,5 s | 29,33% → 29,33% | 50,56 → 50,56 s | 39,55% → 39,55% | 50,80 → 50,80 s |
| 1 s | 30,58% → 83,34% | 52,32 → 59,88 s | 25,16% → 82,76% | 49,07 → 57,37 s |
| 2 s | 24,76% → 96,48% | 49,22 → 56,81 s | 24,44% → 96,48% | 49,38 → 56,86 s |

Ở độ trễ 1 s, một đề xuất về với tuổi khoảng 1 s. Trong thời gian chờ đáp án tiếp theo, tuổi `t - t_obs` có thể vượt 1,5 s nên bước kiểm lại hủy kế hoạch đang chạy. Trên eval tại mức này, cổng bật làm takeover/lần tăng 3,8 → 14,8 và chỉ còn 3/5 lượt tới đích. Ở 2 s, đề xuất hợp đồng đúng đã quá tuổi khi về. Với cổng bật, expert giữ quyền trong lúc chờ replan gần như cả lượt, nên eval chỉ ghi 1,0 takeover/lần dù tỷ lệ khung human đạt 96,48%. Tại 2 s, eval có 5/5 lượt tới đích khi bật cổng, so với 4/5 khi tắt. Thời gian trong bảng là trung bình trên các lượt tới đích của từng điều kiện, với số lượt tương ứng ở bảng trên.

## 3. Trao quyền và dữ liệu (TN E)

Seed eval, τ = 0,4, guard mặc định, độ trễ 0,5 s. Takeover ép giữ 2 s, lúc bận là 0,5 s sau khi bắt đầu cắt làn và lúc vắng là t = 2 s. Cột reject tính số takeover do cổng từ chối trong vòng 2 s sau hand-back, trung bình theo lượt.

| Lúc ép | handback | Tới đích / va chạm / timeout (trên 5) | Takeover/lần | Reject sau hand-back |
|---|---|---:|---:|---:|
| không ép | replan | 4 / 1 / 0 | 7,0 | 2,4 |
| bận | replan | 5 / 0 / 0 | 7,6 | 2,4 |
| bận | resume | 5 / 0 / 0 | 11,6 | 6,4 |
| vắng | replan | 5 / 0 / 0 | 7,8 | 2,2 |
| vắng | resume | 5 / 0 / 0 | 12,0 | 7,0 |

Sau khi expert giữ quyền 2 s, `resume` có thể trả lại kế hoạch cũ. Quan sát gốc đã qua ngưỡng tuổi 1,5 s và vị trí của các xe có thể khác, nên giám sát ở bước sau có thể yêu cầu takeover mới. `replan` hủy yêu cầu đang bay, tiếp tục để expert lái khi chờ và chỉ trả quyền sau khi đề xuất mới qua hai cổng. Trên eval lúc bận, chuyển từ resume sang replan giảm 4,0 takeover/lần và 4,0 reject/lần. Lúc vắng, hai mức giảm lần lượt là 4,2 và 4,8. Cả bốn điều kiện ép đều có 0/5 va chạm. Đối chứng không ép/replan có ít takeover hơn cả hai điều kiện ép/replan (7,0 so với 7,6 và 7,8), nhưng có 1/5 va chạm. Chỉ số takeover đo tải can thiệp. Va chạm và tỷ lệ tới đích cần được đọc riêng để đánh giá kết quả.

Tệp [frames.csv](../../src/av/results/frames.csv) lấy lượt tuning đầu tiên (seed `1797282321`, bận + replan, τ = 0,4, guard mặc định, độ trễ 0,5 s). Có **1.020 khung, 306 khung human và 6 đoạn takeover**. `frame_index` và timestamp giữ thứ tự, còn `segment_id` nối các khung human liên tiếp thành đoạn. Khi ghép với quan sát đồng bộ, các đoạn này có thể cung cấp cặp quan sát và hành động expert cho dữ liệu kiểu LeRobot. Lấy mẫu chỉ quanh takeover có thể thiên về trạng thái nguy hiểm hoặc cảnh expert can thiệp. Một mô hình học từ tập đó có thể thiếu dữ liệu điều khiển trong cảnh đi bình thường.

## 4. Giới hạn

1. **ToyVLM tiêm lỗi.** AUROC phụ thuộc cách bộ sinh dựng nhóm phiếu cho `unsure` và `confident`. Một VLM thật có thể mắc lỗi có tương quan khác và làm đổi thứ hạng các ngưỡng τ.
2. **Expert là script.** Expert của simulator có thể lái ngay khi cờ takeover bật. Số khung human và kết quả va chạm không đo được thời gian nhận biết, phản ứng và tải của một người lái thật.
3. **Cảm biến và giao thông mô phỏng.** Bộ giám sát dùng danh sách vật thể có nhiễu và có rớt phát hiện. Xe khác chạy theo kịch bản và không phản ứng với ego. Các trường hợp chèn làn, nhường đường hoặc bỏ sót đồng loạt ngoài kịch bản có thể làm đổi hiệu quả guard làn và TTC.
4. **Độ trễ đặt sẵn.** Mỗi điều kiện dùng mức trễ cố định. Mốc 1 s trong lưới C phụ thuộc lịch truy vấn và cổng 1,5 s của lab, chưa cho biết phân phối trễ hay ngưỡng phù hợp trên phần cứng thật.

## 5. Bonus

### Giảm tốc thay takeover (+4)

So trên 5 seed tuning, τ = ∞, cổng tuổi tắt, độ trễ 0,5 s, `replan`. Mỗi cặp ghi **không fallback → có fallback** cho cùng thiết kế guard.

| Guard | Takeover/lần | Va chạm / 5 | Timeout / 5 | Fallback/lần |
|---|---:|---:|---:|---:|
| none | 0,0 → 0,0 | 1 → 1 | 0 → 0 | 0,0 → 0,0 |
| contract | 1,8 → 0,0 | 1 → 1 | 0 → 0 | 0,0 → 2,4 |
| lane | 6,2 → 0,0 | 0 → 1 | 0 → 0 | 0,0 → 13,2 |
| lane_ttc1.5 | 6,2 → 0,0 | 0 → 0 | 0 → 0 | 0,0 → 14,2 |
| lane_ttc3 | 5,6 → 0,0 | 0 → 0 | 0 → 0 | 0,0 → 14,6 |
| lane_ttc4.5 | 6,2 → 0,0 | 0 → 0 | 0 → 0 | 0,0 → 15,6 |

Với `lane_ttc3` trên tuning, giảm tốc giữ 0/5 va chạm và 0/5 timeout, đổi 5,6 takeover/lần thành 14,6 lượt kích hoạt fallback mỗi lần chạy. Với `lane` cùng điều kiện, fallback giảm takeover từ 6,2 về 0,0 nhưng va chạm tăng từ 0/5 lên 1/5. Khi chỉ thay đổi bằng SLOW giữ làn, xe giảm tốc theo khoảng hở trong làn hiện tại. Expert có thể chọn đổi làn nếu tìm được khoảng trống, nên hai cách phản ứng có quỹ đạo và kết quả an toàn khác nhau.

### D · Cửa sổ nhãn trước takeover (+3)

Precision và recall là trung bình theo seed của 5 lượt tuning tại τ = 0,4, guard mặc định, độ trễ 0,5 s và `replan`. Nhãn dự báo đánh dấu các khung trong W giây trước takeover. Nhãn đích do simulator tái dựng từ log đề xuất lỗi đã được nhận và thực thi.

| W (s) | Precision | Recall |
|---|---:|---:|
| 0,5 | 0,349 | 0,489 |
| 1 | 0,207 | 0,556 |
| 2 | 0,105 | 0,560 |
| 3 | 0,076 | 0,567 |

Mở cửa sổ từ 0,5 s lên 3 s chỉ tăng recall 0,489 → 0,567, còn precision giảm 0,349 → 0,076. Nhiều khung trước một takeover vẫn đang chạy kế hoạch hợp lệ, chẳng hạn khi guard chặn một đề xuất mới trước khi hệ 1 thực thi. Một đề xuất lỗi có thể chạy xa thời điểm can thiệp hoặc qua hết lượt mà không bị chặn. Nhãn theo thời gian vì vậy có cả dương tính giả và âm tính giả khi dùng để học sửa lỗi.

### F · Jerk lúc đổi quyền (+3)

So trên 5 seed tuning, τ = 0,4, guard mặc định, độ trễ 0,5 s và `replan`. Mỗi cột jerk là trung bình theo lượt của giá trị cực đại trong nhóm khung tương ứng. Cửa sổ quanh điểm đổi quyền là ±0,5 s.

| Thời gian blend | Peak quanh đổi quyền (m/s³) | Peak ở phần còn lại (m/s³) | n_switch | Va chạm / 5 |
|---|---:|---:|---:|---:|
| 0 s | 133,69 | 10,67 | 51 | 1 |
| 0,5 s | 13,86 | 10,80 | 66 | 0 |

Blend trong 0,5 s giảm peak quanh lúc đổi quyền khoảng 89,6%. Peak ngoài cửa sổ thay đổi từ 10,67 lên 10,80 m/s³. Nội suy trong 10 bước giúp giảm bước nhảy của lệnh lái và gia tốc. Hai cấu hình có tổng số lần đổi quyền khác nhau (51 và 66) và đi qua các quỹ đạo khác nhau. Mức va chạm 1/5 và 0/5 mô tả hai tập lượt tuning mô phỏng này.

## Ghi nhận hỗ trợ

**Phần thực hiện cá nhân.** Tôi chạy lại bộ kiểm thử, đọc và kiểm tra mã AV, đọc số liệu từ các lượt chạy và rà soát kết quả trình bày trong báo cáo.

**Hỗ trợ.** Codex hỗ trợ triển khai mã, chạy kiểm thử và thí nghiệm, soạn bản nháp dự đoán và báo cáo.
