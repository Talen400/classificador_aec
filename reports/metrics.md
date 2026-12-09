# Métricas (teste temporal)

- Corte temporal (quantil 0.8): 2017-01-09
- Treino: 131414 | Teste: 32705
- Classes (após agrupar raras em `outros`): 24

## Resultado

- Acurácia: 0.806
- F1 macro: 0.615
- F1 ponderado: 0.813

## Classification report

```text
                    precision    recall  f1-score   support

            asmais     0.0217    0.0909    0.0351        11
               bbc     0.0000    0.0000    0.0000         4
           ciencia     0.5707    0.7197    0.6366       314
           colunas     0.8741    0.7073    0.7819      5576
            comida     0.0136    1.0000    0.0268         3
         cotidiano     0.8496    0.8358    0.8426      3466
          educacao     0.5731    0.8659    0.6898       276
empreendedorsocial     0.7675    0.8455    0.8046       246
  equilibrioesaude     0.5486    0.7500    0.6337       376
           esporte     0.9437    0.9454    0.9445      2251
          folhinha     0.0145    1.0000    0.0286         1
         ilustrada     0.8495    0.8605    0.8550      3377
      ilustrissima     0.4990    0.7040    0.5840       348
           mercado     0.8615    0.7508    0.8024      4434
             mundo     0.8888    0.8918    0.8903      3918
           opiniao     0.9674    0.9435    0.9553      1008
            outros     0.4160    0.2072    0.2766       777
    paineldoleitor     0.9868    0.9373    0.9614       319
             poder     0.8118    0.8753    0.8424      4121
          saopaulo     0.5829    0.7611    0.6602       628
         sobretudo     0.8057    0.7378    0.7703       534
               tec     0.2889    0.8667    0.4333       180
           turismo     0.6130    0.8222    0.7024       343
                tv     0.5309    0.6649    0.5904       194

          accuracy                         0.8060     32705
         macro avg     0.5950    0.7410    0.6145     32705
      weighted avg     0.8299    0.8060    0.8129     32705
```
