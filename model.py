import os, sys, signal, json
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model, callbacks
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, ConfusionMatrixDisplay
)
from sklearn.utils.class_weight import compute_class_weight

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# =========================================================
# CONFIG
# =========================================================

CFG = {
    "data_dir":        "data",
    "output_dir":      "output",
    "checkpoint_dir":  "output/ckpt",
    "state_path":      "output/train_state.json",
    "best_model_path": "output/best_model.keras",
    "history_path":    "output/history.json",

    "img_size":    299,
    "batch_size":  16,
    "num_epochs":  40,

    "lr":           1e-4,
    "weight_decay": 1e-4,

    "dropout":         0.40,
    "label_smoothing": 0.05,

    "val_split":  0.15,
    "test_split": 0.10,

    "seed":           42,
    "unfreeze_epoch": 8,
    "patience":       8,

    "label_map": {"Real": 0, "Fake": 1},
}

os.makedirs(CFG["output_dir"], exist_ok=True)
os.makedirs(CFG["checkpoint_dir"], exist_ok=True)

tf.random.set_seed(CFG["seed"])
np.random.seed(CFG["seed"])

# =========================================================
# CTRL+C PAUSE SUPPORT
# =========================================================

_STOP = False

def _signal_handler(sig, frame):
    global _STOP
    _STOP = True
    print("\n[PAUSE] Ctrl+C detected — will checkpoint after this epoch")

signal.signal(signal.SIGINT, _signal_handler)

class PauseCheckpoint(callbacks.Callback):

    def __init__(self, state, xception_base):
        super().__init__()
        self.state = state
        self.base = xception_base

    def save_state(self, epoch, logs):

        ckpt = os.path.join(
            CFG["checkpoint_dir"],
            f"epoch_{epoch+1:03d}.keras"
        )

        self.model.save(ckpt)

        self.state["last_epoch"] = epoch + 1
        self.state["last_ckpt"] = ckpt
        self.state["base_trainable"] = self.base.trainable

        with open(CFG["state_path"], "w") as f:
            json.dump(self.state, f, indent=2)

        print(f"[CKPT] Saved checkpoint → {ckpt}")

    def on_epoch_end(self, epoch, logs=None):

        self.save_state(epoch, logs)

        if _STOP:
            print("[PAUSE] Training paused. Run script again to resume.")
            self.model.stop_training = True


# =========================================================
# SRM FILTER BANK
# =========================================================

def make_srm_kernels():

    f1 = np.array([
        [0,0,0,0,0],
        [0,-1,2,-1,0],
        [0,2,-4,2,0],
        [0,-1,2,-1,0],
        [0,0,0,0,0]
    ], np.float32)/4

    f2 = np.array([
        [-1,2,-2,2,-1],
        [2,-6,8,-6,2],
        [-2,8,-12,8,-2],
        [2,-6,8,-6,2],
        [-1,2,-2,2,-1]
    ], np.float32)/12

    f3 = np.array([
        [0,0,0,0,0],
        [0,0,0,0,0],
        [0,1,-2,1,0],
        [0,0,0,0,0],
        [0,0,0,0,0]
    ], np.float32)/2

    kernels = []

    for k in [f1,f2,f3]:
        for r in range(4):
            kernels.append(np.rot90(k,r))
        kernels.append(np.fliplr(k))
        kernels.append(np.flipud(k))

    kernels = np.stack(kernels[:30])
    kernels = kernels[:,:,:,None]

    return kernels.transpose(1,2,3,0)

class SRMStream(layers.Layer):

    def __init__(self, out_ch=64):
        super().__init__()

        self.srm = tf.constant(make_srm_kernels(),dtype=tf.float32)

        self.bn1 = layers.BatchNormalization()
        self.conv = layers.Conv2D(out_ch,1,use_bias=False)
        self.bn2 = layers.BatchNormalization()
        self.gap = layers.GlobalAveragePooling2D()

    def call(self,x,training=False):

        x = tf.reduce_mean(x,axis=-1,keepdims=True)

        out = tf.nn.conv2d(x,self.srm,[1,1,1,1],"SAME")

        out = self.bn1(out,training=training)
        out = tf.nn.relu(out)

        out = self.conv(out)

        out = self.bn2(out,training=training)
        out = tf.nn.relu(out)

        return self.gap(out)

# =========================================================
# MODEL
# =========================================================

def build_model():

    inp = keras.Input((CFG["img_size"],CFG["img_size"],3))

    base = keras.applications.Xception(
        include_top=False,
        weights="imagenet",
        pooling="avg",
        input_shape=(CFG["img_size"],CFG["img_size"],3)
    )

    base.trainable=False

    xc = base(inp)

    srm = SRMStream()(inp)

    fused = layers.Concatenate()([xc,srm])

    x = layers.BatchNormalization()(fused)

    x = layers.Dropout(CFG["dropout"])(x)

    x = layers.Dense(256,activation="relu")(x)

    x = layers.BatchNormalization()(x)

    x = layers.Dropout(0.2)(x)

    x = layers.Dense(128,activation="relu")(x)

    x = layers.BatchNormalization()(x)

    x = layers.Dropout(0.1)(x)

    out = layers.Dense(1,activation="sigmoid")(x)

    model = Model(inp,out)

    return model, base

# =========================================================
# DATASET
# =========================================================

EXTENSIONS = (".jpg",".jpeg",".png",".bmp",".webp")

def collect_files(data_dir,label_map):

    paths=[]
    labels=[]

    for name,label in label_map.items():

        folder=os.path.join(data_dir,name)

        for root,_,files in os.walk(folder):

            for f in files:

                if f.lower().endswith(EXTENSIONS):

                    paths.append(os.path.join(root,f))
                    labels.append(label)

    print("[INFO] Images:",len(paths))

    return np.array(paths),np.array(labels)

def decode_image(path):

    raw=tf.io.read_file(path)

    img=tf.image.decode_image(raw,channels=3,expand_animations=False)

    img=tf.image.resize(img,[CFG["img_size"],CFG["img_size"]])

    img=tf.cast(img,tf.float32)/127.5 -1

    return img

def make_dataset(paths,labels,augment=False):

    ds=tf.data.Dataset.from_tensor_slices((paths,labels))

    if augment:
        ds=ds.shuffle(len(paths))

    def load(p,l):

        img=decode_image(p)

        if augment:

            img=tf.image.random_flip_left_right(img)
            img=tf.image.random_flip_up_down(img)
            img=tf.image.random_brightness(img,0.15)
            img=tf.image.random_contrast(img,0.85,1.15)

        return img,tf.cast(l,tf.float32)

    ds=ds.map(load,num_parallel_calls=tf.data.AUTOTUNE)

    ds=ds.batch(CFG["batch_size"])

    ds=ds.prefetch(tf.data.AUTOTUNE)

    return ds

# =========================================================
# COMPILE
# =========================================================

def compile_model(model,lr):

    model.compile(

        optimizer=keras.optimizers.AdamW(
            learning_rate=lr,
            weight_decay=CFG["weight_decay"],
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-7,
            clipnorm=1.0
        ),

        loss=keras.losses.BinaryCrossentropy(
            label_smoothing=CFG["label_smoothing"]
        ),

        metrics=["accuracy"]
    )

# =========================================================
# EVALUATION
# =========================================================

def evaluate_and_save(model,test_ds,test_labels):

    print("\n[EVAL] Running evaluation...")

    y_prob=model.predict(test_ds).ravel()

    y_pred=(y_prob>=0.5).astype(int)

    report=classification_report(
        test_labels,
        y_pred,
        target_names=["Real","Fake"]
    )

    print(report)

    with open(os.path.join(CFG["output_dir"],"classification_report.txt"),"w") as f:
        f.write(report)

    cm=confusion_matrix(test_labels,y_pred)

    fig,ax=plt.subplots()

    disp=ConfusionMatrixDisplay(cm,display_labels=["Real","Fake"])

    disp.plot(ax=ax,colorbar=False)

    plt.savefig(os.path.join(CFG["output_dir"],"confusion_matrix.png"))

    try:

        auc=roc_auc_score(test_labels,y_prob)

        fpr,tpr,_=roc_curve(test_labels,y_prob)

        fig,ax=plt.subplots()

        ax.plot(fpr,tpr,label=f"AUC={auc:.4f}")
        ax.plot([0,1],[0,1],"k--")

        ax.legend()

        plt.savefig(os.path.join(CFG["output_dir"],"roc_curve.png"))

        print("[EVAL] AUC:",auc)

    except:

        print("ROC skipped")

# =========================================================
# MAIN
# =========================================================

def main():

    paths,labels=collect_files(
        CFG["data_dir"],
        CFG["label_map"]
    )

    n=len(paths)

    idx=np.random.permutation(n)

    n_test=int(n*CFG["test_split"])
    n_val=int(n*CFG["val_split"])

    train_idx=idx[:n-n_test-n_val]
    val_idx=idx[n-n_test-n_val:n-n_test]
    test_idx=idx[n-n_test:]

    train_ds=make_dataset(paths[train_idx],labels[train_idx],True)
    val_ds=make_dataset(paths[val_idx],labels[val_idx])
    test_ds=make_dataset(paths[test_idx],labels[test_idx])

    tr_labels=labels[train_idx]

    classes=np.unique(tr_labels)

    weights=compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=tr_labels
    )

    cw={int(c):float(w) for c,w in zip(classes,weights)}

    state={
        "last_epoch":0,
        "last_ckpt":None,
        "base_trainable":False
    }

    if os.path.exists(CFG["state_path"]):

        with open(CFG["state_path"]) as f:
            state=json.load(f)

        print("[RESUME] Epoch",state["last_epoch"])

    model,base=build_model()

    compile_model(model,CFG["lr"])

    initial_epoch=state["last_epoch"]

    if state["last_ckpt"] and os.path.exists(state["last_ckpt"]):

        try:

            model.load_weights(state["last_ckpt"])

            print("[RESUME] Loaded checkpoint")

        except Exception as e:

            print("[WARN] Failed loading checkpoint:",e)

    pause=PauseCheckpoint(state,base)

    early=callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=CFG["patience"],
        restore_best_weights=True
    )

    reduce=callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-7
    )

    history=model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=CFG["num_epochs"],
        initial_epoch=initial_epoch,
        class_weight=cw,
        callbacks=[pause,early,reduce]
    )

    if not _STOP:

        model.save(CFG["best_model_path"])

        print("[DONE] Model saved")

        evaluate_and_save(
            model,
            test_ds,
            labels[test_idx].astype(int)
        )

    else:

        print("[PAUSED] Run script again to resume")

if __name__=="__main__":
    main()