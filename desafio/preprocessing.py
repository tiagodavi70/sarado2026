import pandas as pd
import time

def preprocessing():
    start = time.time()
    X = pd.DataFrame([])
    y = pd.DataFrame([])
    for i in range(1,49):        
        df = pd.read_parquet(f"data/Train_{i}.parquet")
        df["cycle"] = df["file_id"].apply(lambda x: x.split("_")[2]).astype(int)
        colunas_sensor = [d for d in list(df.columns) if d not in colunas_nao_sensor]
        dfp = df[colunas_sensor + ["cycle", "phase"]].groupby(["cycle", "phase"]).mean().reset_index()
        
        df_opening = dfp[dfp["phase"] == "opening"].drop(["phase"], axis=1)
        df_closing = dfp[dfp["phase"] == "closing"].drop(["phase"], axis=1)
        
        map_open = {}
        for d in colunas_sensor:
            map_open[d] = d + "_mean_open"
        df_opening = df_opening.rename(map_open, axis="columns").reset_index().drop(["index", "cycle"], axis=1)
        map_close = {}
        for d in colunas_sensor:
            map_close[d] = d + "_mean_close"
        df_closing = df_closing.rename(map_close, axis="columns").reset_index().drop(["index", "cycle"], axis=1)
        
        df_concat = pd.concat([df_opening, df_closing], axis=1)
        
        df_rul = df[["cycle", "RUL"]].groupby("cycle").mean().astype(int).reset_index().drop("cycle", axis=1)
        if len(X.columns) != 0:
            X = pd.concat([X, df_concat]).reset_index().drop("index", axis=1)
        else:
            X = df_concat
        
        if len(y.columns) != 0:
            y = pd.concat([y, df_rul]).reset_index().drop("index", axis=1)
        else:
            y = df_rul
    
        if (i % 6 == 0) or (i == 1):
            print(f"Ficheiro: {i}")
    
    print("Tempo total:" + str((time.time() - start)))
    print(X.shape, y.shape)

    return X, y