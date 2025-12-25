import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

def fill_empty(data):
    data['Age'] = data['Age'].fillna(data['Age'].median())      # vul leeftijd in met median leeftijd
    return data

# first look at the data: what is relevant? what is numerical? what can i add? 

def create_new_features(data):
    import pandas as pd
    data['named_smith'] = data['Name'].str.contains('smith', na=False).astype(int)
    data['length_of_name'] = data['Name'].str.len()
    data['is_alone'] = ((data['SibSp'] == 0) & (data['Parch'] == 0)).astype(int) 
    data['is_child'] = (data['Age'] < 12).astype(int)
    data['is_baby'] = (data['Age'] < 3).astype(int)
    bins = list(range(0, 101, 5))  # 0–10–20–...–100
    data['Age_bin'] = pd.cut(
        data['Age'],
        bins=bins,
        right=False,        # [0,10), [10,20), ...
        include_lowest=True
    )
    bins2 = list(range(0, 101, 10))  # 0–10–20–...–100
    data['Age_bin2'] = pd.cut(
        data['Age'],
        bins=bins2,
        right=False,        # [0,8), [8,16), ...
        include_lowest=True
    )
    # add a column for fare
    data['expensive'] = (data['Fare'] > data['Fare'].mean()).astype(int)
    
    # add a colum for deck
    #df['Cabin'].value_counts()
    
    # deck A is boven deck G is beneden.....................................................
    data['deck'] = data['Cabin'].str[0]
    data['deck'].value_counts()
    return data


# i can make categories one-hot-encoded for pclass, sex, embarked location

def one_hot_encode(column, df):
    ohe = pd.get_dummies(df[column], prefix=column, dtype=int)
    df = df.drop(column, axis=1)
    df = df.join(ohe)
    return df

def one_hot_encode_titanic(data):
    data = one_hot_encode('Pclass', data)
    data = one_hot_encode('Sex', data)
    data = one_hot_encode('Embarked', data)
    data = one_hot_encode('Age_bin', data)
    data = one_hot_encode('Age_bin2', data)
    data = one_hot_encode('deck', data)
    return data

# i can make categories one-hot-encoded for pclass, sex, embarked location

def one_hot_encode(column, df):
    ohe = pd.get_dummies(df[column], prefix=column, dtype=int)
    df = df.drop(column, axis=1)
    df = df.join(ohe)
    return df

def one_hot_encode_titanic(data):
    data = one_hot_encode('Pclass', data)
    data = one_hot_encode('Sex', data)
    data = one_hot_encode('Embarked', data)
    data = one_hot_encode('Age_bin', data)
    data = one_hot_encode('Age_bin2', data)
    data = one_hot_encode('deck', data)
    return data

# lets drop some stupid columns to get to a prediction faster

def drop_unused(df):
    df = df.drop('Name', axis=1)
    df = df.drop('Ticket', axis=1)
    df = df.drop('Cabin', axis=1)
    return df

def show_correlation(df):
    # ik wil een correlatie zien
    df.corr()['Survived'].sort_values()

def drop_low_correlating_features(df):
    # laat de laagste correlaties zien
    THRESHOLD = 0.04
    corr = df.corr(numeric_only=True)['Survived'].drop('Survived')
    corr_abs = corr.abs().sort_values()
    low_corr_features = corr_abs[corr_abs < THRESHOLD].index
    low_corr_features
    df = df.drop(columns=low_corr_features)
    return df


def data_preparation(df):
    df = fill_empty(df)
    df = create_new_features(df)
    df = one_hot_encode_titanic(df)
    df = drop_unused(df)
    show_correlation(df)
    df = drop_low_correlating_features(df)

def analysis(df):
    df.groupby('Sex_male')['Survived'].mean().plot(kind='bar')
    df.plot.scatter(x='Age', y='Survived', alpha=0.2)
    df['AgeBin'] = pd.cut(df['Age'], bins=10)
    df.groupby('AgeBin')['Survived'].mean().plot(kind='bar')
    df = df.drop('AgeBin', axis=1)
    df.corr(numeric_only=True)['Survived'].sort_values(ascending=False)
    plt.figure(figsize=(8,6))
    sns.heatmap(
        df.corr(numeric_only=True),
        annot=True,
        cmap='coolwarm'
    )

def train_split_and_scale(df):
    target = "Survived"
    X = df.drop(columns=[target])
    y = df[target]
    # (optioneel) NaN fix: NN's houden niet van NaN
    X = X.fillna(0)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s   = scaler.transform(X_val)

    return (X_train)


def train_model(df):
    model = keras.Sequential([
        layers.Input(shape=(X_train_s.shape[1],)),
        layers.Dense(32, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="sigmoid")   # binary classification
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    history = model.fit(
        X_train_s, y_train,
        validation_data=(X_val_s, y_val),
        epochs=50,
        batch_size=32,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=8, restore_best_weights=True
            )
        ],
        verbose=1
    )


def train(df):
    train_split_and_scale(df)
    train_model(df)


def plot_loss_and_accuracy(df):
    plt.figure()
    plt.plot(history.history['loss'], label='train loss')
    plt.plot(history.history['val_loss'], label='val loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.show()

def evaluate():
    val_loss, val_acc = model.evaluate(X_val_s, y_val, verbose=0)
    print("val_acc:", val_acc)
    # 0.81

def run_on_test_set(X, test_csv):
    test_df = pd.read_csv('/kaggle/input/titanic/test.csv')
    X_test = test_df[X.columns].fillna(0)
