from fastapi import FastAPI

app = FastAPI(title="Claus Amazon API")


@app.get("/health")
async def health_check():
    return {"status": "ok"}
