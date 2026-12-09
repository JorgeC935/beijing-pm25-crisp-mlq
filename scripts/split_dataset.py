from pathlib import Path
import argparse
import pandas as pd


def split_dataset(source, destination):
    frame = pd.read_csv(source, dtype=str, keep_default_na=False)
    frame = frame.sort_values(['year','month','day','hour'],key=lambda col: pd.to_numeric(col)).reset_index(drop=True)
    if len(frame) != 35064 or frame.duplicated(['year','month','day','hour']).any() or not frame.station.eq('Wanliu').all():
        raise ValueError('Utiliza el CSV original de 35.064 horas de Wanliu.')
    destination.mkdir(parents=True,exist_ok=True)
    names = ['Wanliu_01_Inicial.csv','Wanliu_02_Ampliacion.csv','Wanliu_03_Ampliacion.csv']
    parts = [frame.iloc[:21038],frame.iloc[21038:31558],frame.iloc[31558:]]
    for name, part in zip(names,parts):
        part.to_csv(destination/name,index=False)
        print(name,len(part))
    example=parts[1].iloc[:2].copy()
    invalid=parts[2].iloc[:2].copy()
    invalid.loc[invalid.index[0],'hour']='99'
    invalid.loc[invalid.index[1],'station']='Otra'
    conflict=example.iloc[[0]].copy()
    conflict['PM2.5']='9999'
    pd.concat([example,invalid,conflict],ignore_index=True).to_csv(destination/'Wanliu_04_Prueba_Duplicados_Invalidos.csv',index=False)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('--destination',type=Path,default=Path('data/raw'))
    args=parser.parse_args()
    split_dataset(args.source,args.destination)
