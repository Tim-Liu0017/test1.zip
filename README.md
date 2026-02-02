# 3DV.zip

## Install
- Follow `sogs` readme
- For benchmark utils, install gaussian splatting dependency (FCGS)


## Dataset
```
data
├── lhm
     ├── boxing1

├── mv-motion
```

## Run
```
python codec.py -d lhm/boxing1 --sh_degree 0
python codec.py -d mv-motion/p2_guitar --sh_degree 3 --qp 0
```
