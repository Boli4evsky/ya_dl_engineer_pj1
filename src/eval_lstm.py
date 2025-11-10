#from rouge_score import rouge_scorer
import torch
import evaluate

def rouge_score(predicted_texts, references_texts):
    rouge = evaluate.load("rouge")
    results = rouge.compute(predictions=predicted_texts, references=references_texts)
    return results
    
def evaluate_rouge_lstm(model, test_texts, tokenizer, device='cpu', max_len=20):
    test_texts = test_texts.tolist()
    scorer = rouge_score
    model.to(device)
    model.eval()
    scores = []

    for line in test_texts:
        full_text = line
        for i in range(1, len(line.split())):
            short_text = ' '.join(line.split()[:i])
            short_seq = tokenizer.encode(short_text)[:-1]
            generated_seq = model.generate(short_seq, max_len=20, tokenizer=None, device=device)
            generated_text = tokenizer.decode(generated_seq, skip_special_tokens=True)
            score = scorer([generated_text], [full_text])
            scores.append(score)
    avg_rouge1 = sum([s['rouge1'] for s in scores]) / len(scores)
    avg_rouge2 = sum([s['rouge2'] for s in scores]) / len(scores)
    
    return avg_rouge1, avg_rouge2