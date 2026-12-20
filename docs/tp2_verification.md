# TP2 verification

An unchanged run skipped both stages. Changing `data.test_size` from 0.2 to 0.25 reran preprocessing and training. Restoring 0.2 returned the baseline metrics below. Both the workspace and local DVC remote were checked after the final push.

## Pipeline

```text
+--------------------------------+         +-------------------------------+  
| data\raw\ml-1m\ratings.dat.dvc |         | data\raw\ml-1m\movies.dat.dvc |  
+--------------------------------+         +-------------------------------+  
                           ***                  ***                           
                              ****          ****                              
                                  **      **                                  
                               +------------+                                 
                               | preprocess |                                 
                               +------------+                                 
                                      *                                       
                                      *                                       
                                      *                                       
                                  +-------+                                   
                                  | train |                                   
                                  +-------+                                   
+------------------------------+ 
| data\raw\ml-1m\users.dat.dvc | 
+------------------------------+
```

## Metrics

```text
Path                         n_movies    n_ratings    n_test    n_train    n_users    rmse     sparsity
data\processed\metrics.json  3706        1000209      200041    800168     6040       -        0.95532
models\metrics.json          -           -            -         -          -          0.19388  -
```

## Git history before this report

```text
e2b8b8c feat: add DVC pipeline with preprocess and train stages
f045f55 data: add MovieLens dataset versioning with DVC
83e0c43 feat: initial MLOps project structure
```
