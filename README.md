# Support message classifier

Sorts customer-support messages into six categories with a small model that also runs in your browser.

[![CI](https://github.com/bilalsaleem7000/support-message-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/bilalsaleem7000/support-message-classifier/actions/workflows/ci.yml)

**[Try the live demo](https://huggingface.co/spaces/bilal7000/support-message-classifier)** or see the [model page](https://huggingface.co/bilal7000/support-message-distilbert).

![A message is typed and sorted into the Delivery, Product issue or Check by hand compartment](https://huggingface.co/spaces/bilal7000/support-message-classifier/resolve/main/demo.gif)

## Results

Measured on 200 real messages labeled by hand and never used for training.

| Model | Accuracy | Macro-F1 (95% range) | Time per message | GPU cost per 1,000 |
|---|---|---|---|---|
| TF-IDF + logistic regression | 0.685 | 0.633 (0.54–0.71) | 1.3 ms, CPU | none |
| **DistilBERT, fine-tuned** | 0.705 | 0.653 (0.57–0.73) | 7.4 ms, T4 GPU | about $0.0002 |
| Qwen3-4B, which labeled the training data | 0.720 | 0.690 (0.61–0.76) | 389 ms, T4 GPU | about $0.02 |

Always guessing "delivery" scores 0.350 accuracy and 0.086 macro-F1.

**What this shows**

- DistilBERT came close to the LLM that taught it, for about 1% of the GPU time.
- It did not clearly beat the simple baseline. With 200 test messages, the gaps between all three models are within the margin of error.
- On this data, I would try the baseline first in a real project.

Cost assumes batched requests on a fully used T4 at $0.35 an hour (Google Cloud, December 2026) and leaves out the rest of the server.

## How it works

1. **Data:** 3,000 cleaned English messages, sampled from conversations with Amazon support on Twitter.
2. **Labels:** Qwen3-4B labeled 2,000 of them from a written prompt. I labeled a separate 200 by hand for testing.
3. **Training:** the baseline and DistilBERT learned from 1,600 LLM-labeled messages. Another 400 were used to choose settings.
4. **Tracking:** MLflow recorded a comparison of three learning rates and three random seeds. The seed alone moved macro-F1 by about 0.015.
5. **Serving:** a FastAPI app in Docker. GitHub Actions runs the tests, builds the image, starts it and checks a real prediction on every push.
6. **Demo:** an 8-bit ONNX copy (68 MB instead of 268 MB) runs in the browser. It chose the same category as the full model on 97% of the 400 validation messages.

The categories are delivery, returns and refunds, billing and pricing, product issue, digital account, and other.

## Run it

```bash
docker build -t support-api .
docker run --rm -p 8000:8000 support-api
```

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "My parcel was due Monday and still has not arrived."}'
```

```json
{"category": "delivery", "confidence": 0.9707, "needs_review": false}
```

`needs_review` is true when confidence is below 0.6. On the validation messages that flagged 11.5%, and the model was right on 57% of those against 77% of the rest. Interactive docs are at `http://localhost:8000/docs`.

Run the tests with `pip install -r requirements-dev.txt` and `python -m pytest`. The training code is in [`training/train.py`](training/train.py). The messages themselves are not included.

## Limits

- **English only.** It can be confidently wrong in other languages: a Roman Urdu message about a late order was labeled "other" with 0.94 confidence.
- **Overconfident.** Average confidence on the validation messages was 0.84, while accuracy was 0.75.
- **Weak on product issues** (F1 0.51), which it often mistakes for delivery problems.
- **Small test set.** Only 7 of the 200 messages were about billing, so that score is rough.
- **Label review.** After I labeled the 200 messages, an AI assistant flagged 49 that looked inconsistent with my category rules, and I rechecked those myself.
- **One source.** All messages are tweets to one company, and the training labels include the LLM's mistakes.

The next step would be more training data and a new hand-labeled test set.

## Data and license

The messages come from [TNE-AI's Twitter support conversations](https://huggingface.co/datasets/TNE-AI/customer-support-on-twitter-conversation), which appear to be a version of [Customer Support on Twitter](https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter) (CC BY-NC-SA 4.0). The model is shared under that license, for non-commercial use. This is a learning project and is not affiliated with Amazon.
