# ReLSSEn

## Train

**sentence-level training

```bash
train_rl.py \
--model_dir "bert-base-uncased" \
--train_dir "./data/mirror_corpus/stsbenchmark_train_10k_sents_random_sampled.txt" \
--output_dir tmp/bert-base_sents_rl/xlm/ar \
--model_dir "xlm-roberta-large"   # Huggingface pretrained models
--epoch 6 \
--train_batch_size 128 \
--learning_rate 2e-5 \
--max_length 50 \
--infoNCE_tau 0.04 \
--dropout_rate 0.1 \
--drophead_rate 0.0 \
--random_span_mask 5 \
--agg_mode "mean" \
--amp \
--parallel \
--use_cuda 

**Custom data:** For training with your custom corpus, simply set `--train_dir` in the script to your own txt file (one sentence per line). When you do have raw sentences from your target domain, we recommend you always use the in-domain data for optimal performance.


**Word-level training:

train_rl.py \
--model_dir "bert-base-uncased" \
--train_dir "./data/mirror_corpus/en_words_top_10k.txt" \
--output_dir tmp/bert-base_word_rl/en \
--epoch 6 \
--train_batch_size 128 \
--learning_rate 2e-5 \
--max_length 25 \
--infoNCE_tau 0.2 \
--dropout_rate 0.1 \
--drophead_rate 0.0 \
--random_span_mask 0 \
--agg_mode "cls" \
--amp \
--parallel \
--use_cuda 

## Encode 
It's easy to compute your own sentence embeddings:
```python
sentences=["I transform pre-trained language models into universal text encoders."]
embeddings = sentence_embeddings.get_embeddings(sentences, batch_size=1024, max_length=512, agg_mode="cls") 
embeddings = F.normalize(embeddings, p=2, dim=1)
print (embeddings.shape)
```

## Evaluate
Evaluate sentence representations:
```bash
>> python eval.py \
	--model_dir "tmp/bert-base_sents/mirror/checkpoint" \
	--agg_mode "mean" \
	--dataset sent_all
```

Evaluate word representations:
```bash
>> python evaluation/eval.py \
	--model_dir "tmp/bert-base_word/en/checkpoint" \
	--agg_mode "cls" \
	--dataset multisimlex_ENG
```
To test models on other languages, replace `ENG` to your custom languages. See [here](https://multisimlex.com/) for all supported languages on Multi-SimLex.

