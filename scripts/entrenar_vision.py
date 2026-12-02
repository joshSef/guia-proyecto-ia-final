"""Reentrena la misma arquitectura del avance. Usar desde la raíz del proyecto."""
import json, os, time, hashlib
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from datos_visuales import render_evidence

tf.config.threading.set_inter_op_parallelism_threads(2)
tf.config.threading.set_intra_op_parallelism_threads(4)
tf.keras.utils.set_random_seed(42)
clases = ["codigo", "diagrama_arquitectura", "grafica_metricas"]
base = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet",
                                            pooling="avg", input_shape=(224, 224, 3))
base.trainable = False

def infer_batches(model, x, size=10):
    return np.concatenate([model(x[i:i+size], training=False).numpy() for i in range(0,len(x),size)])
data={}
inicio=time.perf_counter()
for split,n in [("train",30),("validation",10),("test",10)]:
    x=np.stack([np.asarray(render_evidence(c,split,i).resize((224,224)),dtype=np.float32)
                for c in clases for i in range(n)])
    data[split]=(infer_batches(base,x),np.repeat(np.arange(3),n))
    print("Características:",split,len(x),flush=True)

head=tf.keras.Sequential([tf.keras.Input((1280,)),tf.keras.layers.Dense(3,activation="softmax")])
head.compile(optimizer=tf.keras.optimizers.Adam(.003),loss="sparse_categorical_crossentropy")
x,y=data["train"]; vx,vy=data["validation"]
rng=np.random.default_rng(42)
best_loss=float("inf"); best_weights=None; espera=0
for epoca in range(30):
    orden=rng.permutation(len(y))
    for idx in np.array_split(orden,6):
        head.train_on_batch(x[idx],y[idx])
    p=head(vx,training=False).numpy()
    perdida=float(-np.log(np.clip(p[np.arange(len(vy)), vy],1e-8,1)).mean())
    if perdida<best_loss:
        best_loss,best_weights,espera=perdida,head.get_weights(),0
    else:
        espera+=1
        if espera>=4: break
head.set_weights(best_weights)
x,y=data["test"]; p=head(x,training=False).numpy(); pred=p.argmax(axis=1)
model=tf.keras.Sequential([tf.keras.Input((224,224,3)),base,head])
archivo=Path("modelos/evidencia.keras")
archivo.parent.mkdir(exist_ok=True)
model.save(archivo)
ext=[]
for f,i in [("codigo",0),("diagrama",1),("grafica",2)]:
    ruta=Path("evidencias/avance2")/(f+".png")
    if not ruta.exists():
        ruta.parent.mkdir(parents=True, exist_ok=True)
        render_evidence(clases[i], "test", 11).save(ruta)
    with Image.open(ruta) as im:
        a=np.asarray(ImageOps.exif_transpose(im).convert("RGB").resize((224,224)),dtype=np.float32)[None]
    scores=model(a,training=False).numpy()[0]
    ext.append({"imagen":f+".png","esperada":clases[i],"resultado":clases[int(scores.argmax())],"puntaje":float(scores.max())})
res={"origen":"Sintético; plantillas por partición. Si no se aportan las muestras originales del Avance 2, el sondeo usa ejemplos sintéticos generados.",
     "tensorflow":tf.__version__,"clases":clases,"particiones":{"train":90,"validation":30,"test":30},
     "epocas":epoca+1,"accuracy":float(accuracy_score(y,pred)),
     "confusion":confusion_matrix(y,pred,labels=[0,1,2]).tolist(),
     "reporte":classification_report(y,pred,labels=[0,1,2],target_names=clases,output_dict=True,zero_division=0),
     "sondeo_externo":ext,"segundos":round(time.perf_counter()-inicio,2),
     "modelo_sha256":hashlib.sha256(archivo.read_bytes()).hexdigest()}
Path("reportes").mkdir(exist_ok=True)
Path("reportes/vision_final.json").write_text(json.dumps(res,indent=2,ensure_ascii=False)+"\n")
print(json.dumps(res,ensure_ascii=False),flush=True)
