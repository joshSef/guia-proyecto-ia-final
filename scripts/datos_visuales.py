"""Generador del Avance 2: tres familias de evidencia y semilla fija."""
import random
from PIL import Image, ImageDraw, ImageFont
SEED = 42
def render_evidence(label, split, index):
    rng = random.Random(f'{SEED}-{label}-{split}-{index}')
    bg = rng.choice(['#fafafa','#ffffff','#eeeeee'])
    im = Image.new('RGB',(256,256),bg); d=ImageDraw.Draw(im)
    font=ImageFont.load_default()
    ink=rng.choice(['#16324f','#222222','#304050'])
    family={'train':0,'validation':1,'test':2}[split]
    if label=='codigo':
        samples=[['import nltk','def responder(texto):','    tokens = tokenizar(texto)','    return clasificar(tokens)'],
                 ['from sklearn import metrics','modelo.fit(X_train, y_train)','pred = modelo.predict(X_test)','print(metrics.accuracy_score(y, pred))'],
                 ['def preparar(imagen):','    imagen = resize(imagen)','    return normalizar(imagen)','resultado = red.predict(datos)']]
        lines=samples[family]
        x=rng.randint(12,25); y=rng.randint(20,45)
        for repeat in range(3):
            for line in lines:
                d.text((x,y),line,font=font,fill=ink);y+=rng.randint(12,16)
    elif label=='diagrama_arquitectura':
        names=['Usuario','Chatbot','Modelo','Respuesta']
        if family==0: boxes=[(15,15,115,65),(140,15,240,65),(15,170,115,225),(140,170,240,225)]
        elif family==1: boxes=[(70,5,190,45),(70,70,190,110),(70,140,190,180),(70,205,190,250)]
        else: boxes=[(5,70,85,120),(90,140,170,195),(170,30,250,85),(165,205,250,250)]
        centers=[]
        for name,box in zip(names,boxes):
            d.rounded_rectangle(box,radius=rng.randint(0,10),outline=ink,width=2)
            d.text((box[0]+4,box[1]+10),name,font=font,fill=ink)
            centers.append(((box[0]+box[2])//2,(box[1]+box[3])//2))
        for a,b in zip(centers,centers[1:]):d.line([a,b],fill=ink,width=2)
    else:
        d.line([(30,15),(30,220),(245,220)],fill=ink,width=2)
        values=[rng.randint(30,180) for _ in range(5)]
        if family==0:
            for i,v in enumerate(values):d.rectangle((40+i*40,220-v,65+i*40,220),fill=ink)
        elif family==1:
            pts=[(40+i*45,220-v) for i,v in enumerate(values)]
            d.line(pts,fill=ink,width=3)
            for x,y in pts:d.ellipse((x-4,y-4,x+4,y+4),fill=ink)
        else:
            for i,v in enumerate(values):d.rectangle((30,25+i*35,30+v,45+i*35),fill=ink)
        d.text((40,235),'Resultados de evaluacion',font=font,fill=ink)
    return im

