import os
import torch
import json
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    AutoModel,
)
# from sentence_transformers import SentenceTransformer

from torch import Tensor
import torch.nn.functional as F

def last_token_pool(last_hidden_states: Tensor,
                 attention_mask: Tensor) -> Tensor:
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    else:
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]


def encode(sentences, max_length=64, agg_mode="cls"):
    # 加载本地模型
    # model_path = "bert-base-uncased" # hf下载模型,不能直接放到本地目录下
    # model_path = "..\evaluation\mirror_model" # mirror_bert训练模型：是pytorch_model.bin格式
    # model_path = "..\evaluation\poly-encoder-hfdownload" # hf下载的poly-encoder模型：是model.safetensors格式
    # model_path = "..\evaluation\poly-encoder-project\\bi_encoder" # poly-encoder工程的基础模型和训练模型
    """已将 safetensors 文件转换为 PyTorch bin 文件"""
    # model_path = "Qwen/Qwen3-Embedding-0.6B"
    # model_path = "..\evaluation\Qwen3-Embedding-0.6B" # 从hf下载目录或本地目录均可加载
    model_path = "xlm-mlm-100-1280"
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, do_lower_case=True, local_files_only=True) # 加不加padding_side='left'不影响
    encoder = AutoModel.from_pretrained(model_path, local_files_only=True)
    # tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side='left')
    # encoder = AutoModel.from_pretrained(model_path)
    # encoder = encoder.cuda()

    # 将文本处理为token
    # sent_toks = tokenizer.batch_encode_plus(
    #     list(sentences),
    #     max_length=max_length,
    #     padding="max_length",
    #     truncation=True,
    #     add_special_tokens=True,
    #     return_tensors="pt")
    sent_toks = tokenizer(
        sentences,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    # sent_toks_cuda = {}
    # for k, v in sent_toks.items():
    #     sent_toks_cuda[k] = v.cuda()
    with torch.no_grad():
        # outputs = encoder(**sent_toks_cuda, return_dict=True, output_hidden_states=False)
        outputs = encoder(**sent_toks, return_dict=True, output_hidden_states=False) # 与encoder(**sent_toks)等价
    last_hidden_state = outputs.last_hidden_state

    # if agg_mode == "cls":
    #     query_embed = last_hidden_state[:, 0]
    # elif agg_mode == "mean":  # including padded tokens
    #     query_embed = last_hidden_state.mean(1)
    # elif agg_mode == "mean_std":
    #     query_embed = (last_hidden_state * query_toks['attention_mask'].unsqueeze(-1)).sum(1) / query_toks[
    #         'attention_mask'].sum(-1).unsqueeze(-1)
    # else:
    #     raise NotImplementedError()
    query_embed = last_token_pool(last_hidden_state, sent_toks['attention_mask'])
    return query_embed

# 批处理生成嵌入
def get_embeddings(sentences, batch_size=1024, max_length=64, agg_mode="cls"):
    """
    Compute embeddings from a list of sentence.
    """
    embedding_table = []
    with torch.no_grad():
        for start in tqdm(range(0, len(sentences), batch_size)):
            end = min(start + batch_size, len(sentences))
            batch = sentences[start:end]
            batch_embedding = encode(batch, max_length=max_length, agg_mode=agg_mode)
            batch_embedding = batch_embedding.cpu()
            embedding_table.append(batch_embedding)
    embedding_table = torch.cat(embedding_table, dim=0)
    return embedding_table

# 输入sentences
# sentences=["I transform pre-trained language models into universal text encoders."]
sentences=['【制度名称】中国航天科技集团公司第九研究院本部培训教育管理办法\n\n【主责部门】人力资源部\n\n【发布日期】2015-12-16\n\n【所属分类】培养与开发管理\n\n【失效日期】...资源部完成培训教育任务,并提供必要的培训教育资源。\n\n\n\n第三章 \xa0\xa0培训内容与形式',
           '第二章 \xa0\xa0职 \xa0\xa0责\n\n\n\n第四条 \xa0\xa0院本部培训教育工作由院人力资源部归口管理,各部门分工负责。\n第五条 \xa0\xa0院人力资源部主要职责为:\n(一)制定院本部培训教育的相关...\xa0院本部员工每人每年接受培训时间应不少于50学时。\n\n\n\n第四章 \xa0\xa0计划制定与实施',
           '第四章 \xa0\xa0计划制定与实施\n\n\n\n第十一条 \xa0\xa0院本部各部门根据实际情况提出相应的培训需求和计划,于每年年初向人力资源部申报。院人力资源部根据院发展战略规划、年度工作要点...培训、留学进修根据集团公司和院的有关规定办理执行。\n\n\n\n第五章 \xa0\xa0学历教育与认证',
           '第五章 \xa0\xa0学历教育与认证\n\n\n\n第十九条 \xa0\xa0参加学历(学位)教育是提高员工专业技能素质的重要途径,鼓励员工结合岗位工作需要和个人职业规划,利用业余时间参加高一级的学历...服务期限及违约赔偿。培训协议由员工与院人力资源部签定。\n\n\n\n第七章 \xa0\xa0考核与奖惩',
           '第六章 \xa0\xa0培训教育经费管理\n\n\n\n第二十二条 \xa0\xa0院本部员工培训教育经费实行预算审批,由院人力资源部统一调控管理,培训教育经费应专款专用。\n第二十三条 \xa0\xa0院本部各部门...十一条 \xa0\xa0本办法由院人力资源部负责解释。\n第三十二条 \xa0\xa0本办法自发布之日起施行。']

# 1. 采用SentenceTransformer加载模型,归一化操作已包含其中
# model_path = "..\evaluation\poly-encoder-project\\bi_encoder"
# model_path = "Qwen/Qwen3-Embedding-0.6B"
# model = SentenceTransformer(model_path)
# embeddings = model.encode(sentences)  # prompt_name="query"：0.07102746,-0.04223723 无这个参数：0.081395596 -0.046603266

# 2. 采用Transformers加载模型，需要增加归一化操作
embeddings = get_embeddings(sentences, batch_size=1024, max_length=512, agg_mode="cls") # 8192.512：tensor(0.0814) tensor(-0.0466)
# # 对嵌入向量使用L2范数归一化,归一化后的向量点积等于余弦相似度
embeddings = F.normalize(embeddings, p=2, dim=1)
print(embeddings[0][0], embeddings[0][-1])
print(embeddings.shape)  # torch.Size([5, 512])

