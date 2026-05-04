# dspy-support-ticket-router

## Português

`dspy-support-ticket-router` é um projeto para testar a ideia central do **DSPy** em um caso de uso muito prático: **roteamento de tickets de suporte por intenção**.

O projeto foi desenhado para mostrar a diferença entre:

- um roteador manual, baseado em regra simples
- uma arquitetura `DSPy-ready`, preparada para otimização de prompts com assinatura estruturada

## Base pública escolhida

- [Banking77](https://huggingface.co/datasets/PolyAI/banking77)

Por que ela foi escolhida:

- é um benchmark clássico de classificação de intenção
- tem textos curtos de usuários
- é excelente para tarefas de roteamento e triagem
- o próprio **DSPy** usa `Banking77` como exemplo de otimização de classificação em sua documentação oficial: [DSPy](https://dspy.ai/)

## Estratégia do projeto

Para manter o projeto leve e reproduzível no GitHub, o runtime local usa uma **amostra pequena inspirada no Banking77**.

Ela simula tickets com duas intenções:

- `cash_withdrawal`
- `beneficiary_transfer`

## O que o projeto faz

1. gera uma base local de tickets inspirada no Banking77;
2. roda um baseline manual por palavras-chave;
3. roda um classificador baseline `DSPy-ready` com assinatura conceitual:
   - `ticket_text -> intent`
4. compara os dois usando:
   - `accuracy`
   - `precision_macro`
   - `recall_macro`
   - `f1_macro`

## O que significa “DSPy-ready” aqui

O projeto ainda é executável sem depender da instalação do DSPy, mas já foi estruturado para mostrar exatamente o tipo de problema em que o DSPy brilha:

- entrada e saída bem definidas
- tarefa objetiva de classificação
- benchmark claro
- espaço para otimizar prompt, instrução e few-shot examples depois

Em uma próxima fase, a ideia seria trocar o baseline atual por algo como:

- `dspy.Predict`
- `dspy.ChainOfThought`
- otimização com `MIPROv2`

## Ferramentas e bibliotecas

- `Python`
- `scikit-learn`
- `csv`
- `json`
- `pathlib`
- `unittest`

Arquivos principais:

- [main.py](/Users/flaviagaia/Documents/CV_FLAVIA_CODEX/dspy-support-ticket-router/main.py)
- [src/data_factory.py](/Users/flaviagaia/Documents/CV_FLAVIA_CODEX/dspy-support-ticket-router/src/data_factory.py)
- [src/modeling.py](/Users/flaviagaia/Documents/CV_FLAVIA_CODEX/dspy-support-ticket-router/src/modeling.py)
- [tests/test_project.py](/Users/flaviagaia/Documents/CV_FLAVIA_CODEX/dspy-support-ticket-router/tests/test_project.py)

## Técnicas utilizadas

### 1. Intent classification

O problema foi formulado como classificação de intenção textual.

### 2. Baseline manual

O projeto inclui um roteador por palavra-chave para servir como referência simples de negócio.

### 3. Baseline supervisionado

O baseline `DSPy-ready` usa:

- `TfidfVectorizer`
- `LogisticRegression`

Isso cria um ponto de comparação objetivo antes de introduzir otimização via DSPy.

### 4. Métricas multiclasses

Mesmo com apenas duas classes no sample local, o projeto já usa:

- `accuracy`
- `precision_macro`
- `recall_macro`
- `f1_macro`

## Resultados atuais

- `dataset_source = banking77_style_local_sample`
- `row_count = 12`
- `intent_count = 2`
- comparação entre:
  - `manual_keyword_router`
  - `signature_ready_classifier_baseline`

## Artefatos gerados

- [data/raw/support_tickets.csv](/Users/flaviagaia/Documents/CV_FLAVIA_CODEX/dspy-support-ticket-router/data/raw/support_tickets.csv)
- [data/raw/public_dataset_reference.json](/Users/flaviagaia/Documents/CV_FLAVIA_CODEX/dspy-support-ticket-router/data/raw/public_dataset_reference.json)
- [data/processed/dspy_support_router_report.json](/Users/flaviagaia/Documents/CV_FLAVIA_CODEX/dspy-support-ticket-router/data/processed/dspy_support_router_report.json)

## Como executar

```bash
python3 main.py
python3 -m unittest discover -s tests -v
python3 -m py_compile main.py src/data_factory.py src/modeling.py tests/test_project.py
```

## Como explicar em entrevista

> Eu escolhi um problema de intent classification porque ele é um ótimo candidato para DSPy: a entrada e a saída são bem definidas, existe uma métrica objetiva e faz sentido comparar um baseline manual com uma arquitetura preparada para otimização de prompts. O projeto mostra exatamente o ponto onde o DSPy agregaria valor na próxima etapa.

## Próximos passos

- integrar `dspy.Predict`
- testar `dspy.ChainOfThought`
- compilar com `MIPROv2`
- ampliar o sample local para mais intenções do Banking77

## English

`dspy-support-ticket-router` is a support ticket intent classification project designed to demonstrate a strong DSPy use case.

It compares a manual keyword router against a DSPy-ready classification baseline on a small local sample inspired by **Banking77**, making it easy to extend later with DSPy signatures, modules, and prompt optimization.
