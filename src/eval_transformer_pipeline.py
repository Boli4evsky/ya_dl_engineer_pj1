from transformers import pipeline
import evaluate

def generate_with_distilgpt2(prompts, device='cpu', max_new_tokens=20):
    generator = pipeline("text-generation", model="distilgpt2", device=device)
    results = []
    for text in prompts:
        gen = generator(text, max_new_tokens=max_new_tokens, do_sample=True, top_k=50, temperature=0.8)
        results.append(gen[0]["generated_text"])
    return results

def rouge_score(predicted_texts, references_texts):
    rouge = evaluate.load("rouge")
    results = rouge.compute(predictions=predicted_texts, references=references_texts)
    return results
    
def evaluate_rouge_distilgpt2(test_texts, device='cpu', max_len=20):
    test_texts = test_texts.tolist()
    scorer = rouge_score
    scores = []

    for line in test_texts:
        full_text = line
        for i in range(1, len(line.split())):
            short_text = ' '.join(line.split()[:i])
            generated_text = generate_with_distilgpt2([short_text], device)
            score = scorer(generated_text, [full_text])
            scores.append(score)
    avg_rouge1 = sum([s['rouge1'] for s in scores]) / len(scores)
    avg_rouge2 = sum([s['rouge2'] for s in scores]) / len(scores)
    
    return avg_rouge1, avg_rouge2