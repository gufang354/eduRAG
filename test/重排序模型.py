from sentence_transformers import CrossEncoder
model1 = CrossEncoder(model_name=r"D:\解压\models\bge-reranker-large")

pairs = [['what is panda?', "what is panda?"],
         ['what is panda?', 'hi'],
         ['what is panda?', 'The giant panda '],
         ]

print(model1.predict(pairs))  # [0.999556  0.003653  0.3362122]