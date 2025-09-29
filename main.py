from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# 1. Crear FastAPI
app = FastAPI(title="Chatbot de Operaciones con Fracciones")

# 2. Cargar dataset desde CSV
# ⚠️ Asegúrate de que dataset.csv está en la misma carpeta que este archivo
data = pd.read_csv("dataset.csv")

# 3. Modelo de clasificación
X = data["respuesta_estudiante"]
y = data["tipo_error"]

vectorizer = TfidfVectorizer()
X_vec = vectorizer.fit_transform(X)

model = MultinomialNB()
model.fit(X_vec, y)

# 4. Esquema de entrada
class RespuestaEntrada(BaseModel):
    pregunta: str
    respuesta_estudiante: str

# 5. Ruta principal
@app.post("/clasificar/")
def clasificar_error(entrada: RespuestaEntrada):
    fila = data[data["pregunta"] == entrada.pregunta]
   
    if fila.empty:
        return {"error": "Pregunta no encontrada en el dataset."}

    respuesta_correcta = fila["respuesta_correcta"].iloc[0]
   
    if entrada.respuesta_estudiante.strip() == respuesta_correcta.strip():
        return {
            "tipo_error": "Ninguno",
            "retroalimentacion": "¡Excelente! Tu respuesta es correcta."
        }

    entrada_vec = vectorizer.transform([entrada.respuesta_estudiante])
    tipo_error = model.predict(entrada_vec)[0]
   
    retro = data[data["tipo_error"] == tipo_error]["retroalimentacion"].iloc[0]
   
    return {
        "tipo_error": tipo_error,
        "retroalimentacion": retro
    }
