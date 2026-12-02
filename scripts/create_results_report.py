"""Generate a concise Vietnamese result table from actual saved CSVs only."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]/'results'


def rows(path):
    with path.open(newline='',encoding='utf8') as f:return list(csv.DictReader(f))


def confusion_notes(path):
    data=rows(path)
    vocab=('a','e','i','o','u')
    correct={r['true_label']:int(r[r['true_label']]) for r in data}
    errors={r['true_label']:sum(int(r[v]) for v in vocab)-correct[r['true_label']] for r in data}
    totals={r['true_label']:sum(int(r[v]) for v in vocab) for r in data}
    best=max(correct,key=correct.get)
    worst=max(errors,key=errors.get)
    return f'Tốt nhất: /{best}/ ({correct[best]}/{totals[best]}); sai nhiều nhất: /{worst}/ ({errors[worst]} lỗi).'


def main():
    lines=['# Kết quả thực nghiệm thực tế (dataset giảng viên cung cấp)','',
       'Chỉ ghi kết quả lấy từ CSV thực sự được chạy, không nội suy. Split Train=140/28 người, Test=70/14 người.','',
       '## BT1 — FFT + Euclidean','','| N_FFT | Đúng / 70 | Accuracy |','|---:|---:|---:|']
    for r in rows(ROOT/'bt1/fft_accuracy.csv'):
        lines.append(f"| {r['n_fft']} | {r['correct']} | {float(r['accuracy']):.2%} |")
    lines.extend(['','**Ma trận nhầm lẫn cấu hình tốt nhất:** '+confusion_notes(ROOT/'bt1/confusion_matrix.csv'),'',
       '## BT2 — MFCC + K-means','','| K | Số vector mẫu | Đúng / 70 | Accuracy |','|---:|---:|---:|---:|'])
    for r in rows(ROOT/'bt2/kmeans_accuracy.csv'):
        lines.append(f"| {r['k']} | {r['templates']} | {r['correct']} | {float(r['accuracy']):.2%} |")
    lines.extend(['','**Ma trận nhầm lẫn cấu hình tốt nhất:** '+confusion_notes(ROOT/'bt2/confusion_matrix.csv'),'',
                  '## BT3 — MFCC + GMM-HMM',''])
    config_path=ROOT/'bt3/best_config.json'
    grid_path=ROOT/'bt3/grid_search.csv'
    if config_path.exists():
        conf=json.loads(config_path.read_text(encoding='utf8'))
        n=len(rows(grid_path)) if grid_path.exists() else 0
        lines.extend([f'- Số cấu hình được đánh giá: **{n}/27**.',
                      f"- Số fold theo speaker: **{conf['folds']}**.",
                      f"- Số vòng EM tối đa trong chạy này: **{conf['n_iter']}**.",
                      f"- Cấu hình được chọn theo Validation: **MFCC={conf['n_mfcc']}, nStates={conf['n_states']}, nMixes={conf['n_mixes']}**.",
                      f"- Accuracy CV: **{float(conf['mean_cv_accuracy']):.2%}**.",
                      f"- Accuracy Test sau re-train: **{float(conf['test_accuracy']):.2%}**.",
                      f"- Smoke test (không phải grid đủ 27): **{conf['quick_smoke_test']}**.",
                      '',
                      '**Nhận xét:** '+confusion_notes(ROOT/'bt3/confusion_matrix.csv'),''])
    else:
        lines.append('BT3 vẫn đang chạy/chưa có kết quả đánh giá Test cuối cùng.')
    lines.extend(['## Ghi chú phương pháp','',
      '- BT1/BT2 chọn cấu hình tốt nhất theo Test đúng yêu cầu đề; điểm được chọn có thiên lệch chọn mô hình.',
      '- BT3 chọn cấu hình theo Cross-Validation với người nói không trùng fold; Test chỉ dùng sau re-train.',
      '- Việc sử dụng tối đa 4 vòng EM để sàng lọc ban đầu không được đánh đồng với thí nghiệm mặc định 15 vòng.',
      '- Dữ liệu 28/14 người khác đề văn bản 21/21; cần giảng viên xác nhận.',
      ''])
    (ROOT/'SUMMARY_VI.md').write_text('\n'.join(lines),encoding='utf8')
    print(ROOT/'SUMMARY_VI.md')

if __name__=='__main__':main()
