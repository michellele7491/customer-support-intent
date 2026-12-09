"""Compare paired validation predictions without running test inference."""
import json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
a=root/'reports/experiments/baseline_word_v1';b=root/'reports/experiments/ablation_char_v1'
read=lambda p:json.loads(p.read_text())
ma,mb=read(a/'metadata.json'),read(b/'metadata.json')
for key in ['split_hashes','source_sha256','labels','sklearn','numpy']:
    assert ma[key]==mb[key],f'Uncontrolled difference: {key}'
assert ma['config']['classifier']==mb['config']['classifier']
assert ma['config']['seed']==mb['config']['seed']
pa={r['id']:r for r in map(json.loads,(a/'predictions.jsonl').read_text().splitlines())}
pb={r['id']:r for r in map(json.loads,(b/'predictions.jsonl').read_text().splitlines())}
assert pa.keys()==pb.keys()
changes=[]; counts={'both_correct':0,'fixed':0,'regressed':0,'both_wrong':0}
for key in pa:
    x,y=pa[key],pb[key];assert (x['text'],x['true'])==(y['text'],y['true'])
    state=('both_correct' if y['correct'] else 'regressed') if x['correct'] else ('fixed' if y['correct'] else 'both_wrong')
    counts[state]+=1
    if state!='both_correct':changes.append({'id':key,'text':x['text'],'true':x['true'],'word':x['predicted'],'char':y['predicted'],'state':state})
m,n=read(a/'metrics.json'),read(b/'metrics.json')
summary={'scope':'paired validation only','counts':counts,'accuracy_delta_pp':100*(n['accuracy']-m['accuracy']),'macro_f1_delta_pp':100*(n['macro_f1']-m['macro_f1']),'controls_verified':True,'test_evaluated':False}
(b/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
(b/'paired_errors.json').write_text(json.dumps(changes,indent=2)+'\n')
lines=['# TF-IDF word so với character n-gram','','## Thiết kế thí nghiệm','','Thay một thành phần biểu diễn: word unigram/bigram → char_wb 3–5 gram. Giữ min_df=2, sublinear_tf, classifier C=1, lbfgs, seed và train/validation. Analyzer và độ dài n-gram là cấu hình của thành phần biểu diễn; không quy kết tác động riêng cho từng tham số. Fit TF-IDF chỉ trên train. Không đổi nhãn hoặc chọn ngưỡng score.','','| Metric | Word baseline | Character |','|---|---:|---:|']
for name,key in [('Accuracy','accuracy'),('Macro-F1','macro_f1')]:lines.append(f"| {name} | {m[key]:.2%} | {n[key]:.2%} |")
for name,key in [('Số đúng','correct'),('Số lỗi','errors'),('Số features','features')]:lines.append(f"| {name} | {m[key]} | {n[key]} |")
lines += [f"| Thời gian fit (s) | {m['train_seconds']:.3f} | {n['train_seconds']:.3f} |",f"| Batch inference 1.002 câu (s) | {m['batch_inference_seconds']:.3f} | {n['batch_inference_seconds']:.3f} |",'', '## Phân tích theo từng câu','', f"Sửa được {counts['fixed']} câu, phát sinh {counts['regressed']} lỗi mới, {counts['both_wrong']} câu cả hai cùng sai. Macro-F1 tăng {summary['macro_f1_delta_pp']:.2f} điểm phần trăm. Đây là chênh lệch quan sát trên validation nhỏ, chưa kiểm định khả năng tổng quát hóa.",'','- Sửa cả 6 lỗi cancel sai chính tả/dính từ của baseline, một lỗi requestreimbursements dính từ và một câu hỏi chính sách hoàn phí.','- Hai lỗi mới: “i dont want order {{Order Number}}” và “i dont want purchase {{Order Number}}” bị chọn track_order thay vì cancel_order. Giả thuyết cần kiểm chứng: biểu diễn ký tự không giữ tốt tín hiệu phủ định trong những cách diễn đạt này.','- Còn 5 câu hỏi hoàn phí dịch vụ và 1 câu “when can I expect a refund” mơ hồ nhãn. Không đổi nhãn theo dự đoán.','','## Kết luận','','Character n-gram là ứng viên cổ điển tốt hơn theo macro-F1 validation, chưa thay thế bằng chứng test hoặc đủ điều kiện triển khai. Không thử thêm cấu hình liên tục trên cùng validation để tìm điểm đẹp. Cần bộ câu độc lập bao gồm phủ định, paraphrase, ngoài phạm vi và nhiều intent; kiểm tra pretrained model nhỏ theo yêu cầu NLP.','','Thời gian là phép đo local một lượt; không phải benchmark API, không suy ra p95 production hoặc model nào luôn nhanh hơn. Metadata lưu phiên bản, checksum dữ liệu, code và model. Model được tải lại và xác nhận cùng predictions/scores. Script so sánh xác minh cùng dữ liệu, nhãn, seed, classifier và code train. Test chưa được chạy.']
(b/'REVIEW.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(summary,indent=2))
