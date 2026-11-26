import os, random, shutil, numpy as np, matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# ==========================================================
# DATASET PATHS
# ==========================================================

burger_path = "/content/VadaPav/burger"
vadapav_path = "/content/VadaPav/vada pav"

print("Burger Images :", len(os.listdir(burger_path)))
print("Vadapav Images:", len(os.listdir(vadapav_path)))

# ==========================================================
# CREATE TRAIN / VALIDATION / TEST
# ==========================================================

split_root = "/content/data"

for split in ["train","validation","test"]:
    for cls in ["burger","vadapav"]:
        os.makedirs(
            os.path.join(split_root,split,cls),
            exist_ok=True
        )

# def split_dataset(source_folder,target_class):

#     images = [
#         f for f in os.listdir(source_folder)
#         if f.lower().endswith(
#             (".jpg",".jpeg",".png",".bmp")
#         )
#     ]

#     random.shuffle(images)

#     total = len(images)

#     train_end = int(0.8*total)
#     val_end = int(0.9*total)

#     train_imgs = images[:train_end]
#     val_imgs   = images[train_end:val_end]
#     test_imgs  = images[val_end:]
def split_dataset(source_folder,target_class):

    images = [
        f for f in os.listdir(source_folder)
        if f.lower().endswith(
            (".jpg",".jpeg",".png",".bmp")
        )
    ]

    random.shuffle(images)

    # Only 10% of original dataset
    sample_size = int(len(images) * 0.10)
    images = images[:sample_size]

    total = len(images)

    train_end = int(0.8 * total)
    val_end = int(0.9 * total)

    train_imgs = images[:train_end]
    val_imgs = images[train_end:val_end]
    test_imgs = images[val_end:]
    for img in train_imgs:
        shutil.copy2(
            os.path.join(source_folder,img),
            os.path.join(split_root,"train",target_class,img)
        )

    for img in val_imgs:
        shutil.copy2(
            os.path.join(source_folder,img),
            os.path.join(split_root,"validation",target_class,img)
        )

    for img in test_imgs:
        shutil.copy2(
            os.path.join(source_folder,img),
            os.path.join(split_root,"test",target_class,img)
        )

split_dataset(burger_path,"burger")
split_dataset(vadapav_path,"vadapav")

# ==========================================================
# TRANSFORMS
# ==========================================================

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])

# ==========================================================
# DATASETS
# ==========================================================

train_dataset = datasets.ImageFolder(
    "/content/data/train",
    transform=transform
)

val_dataset = datasets.ImageFolder(
    "/content/data/validation",
    transform=transform
)

test_dataset = datasets.ImageFolder(
    "/content/data/test",
    transform=transform
)

# ==========================================================
# DATALOADERS
# ==========================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)

print("Classes:",train_dataset.classes)

# ==========================================================
# DEVICE
# ==========================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using Device:",device)

# ==========================================================
# LOSS FUNCTION
# ==========================================================

criterion = nn.CrossEntropyLoss()

# ==========================================================
# EVALUATION FUNCTION
# ==========================================================

def evaluate(model,loader):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images,labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            _,preds = torch.max(outputs,1)

            total += labels.size(0)
            correct += (preds==labels).sum().item()

    return correct/total

# ==========================================================
# GRID SEARCH
# ==========================================================

learning_rates = [1e-5,1e-4,1e-3,1e-2,1e-1]

train_accs = []
val_accs = []

best_lr = None
best_val_acc = 0

for lr in learning_rates:

    print("\nTraining with LR =",lr)

    model = models.resnet50(
        weights=models.ResNet50_Weights.DEFAULT
    )

    model.fc = nn.Linear(
        model.fc.in_features,
        2
    )

    model = model.to(device)

    optimizer = optim.Adam(
        model.parameters(),
        lr=lr
    )

    epochs = 5

    for epoch in range(epochs):

        model.train()

        correct = 0
        total = 0

        for images,labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs,labels)

            loss.backward()

            optimizer.step()

            _,preds = torch.max(outputs,1)

            total += labels.size(0)
            correct += (preds==labels).sum().item()

        train_acc = correct/total

    val_acc = evaluate(model,val_loader)

    train_accs.append(train_acc)
    val_accs.append(val_acc)

    print("Training Accuracy :",train_acc)
    print("Validation Accuracy :",val_acc)

    if val_acc > best_val_acc:

        best_val_acc = val_acc
        best_lr = lr

        torch.save(
            model.state_dict(),
            "best_resnet50_model.pth"
        )

# ==========================================================
# BEST MODEL
# ==========================================================

print("\nBest Learning Rate :",best_lr)
print("Best Validation Accuracy :",best_val_acc)

# ==========================================================
# PLOT
# ==========================================================

plt.figure(figsize=(8,5))

plt.plot(
    learning_rates,
    train_accs,
    marker='o',
    label='Training Accuracy'
)

plt.plot(
    learning_rates,
    val_accs,
    marker='s',
    label='Validation Accuracy'
)

plt.xscale('log')
plt.xlabel("Learning Rate")
plt.ylabel("Accuracy")
plt.title("Training vs Validation Accuracy")
plt.legend()
plt.grid(True)
plt.show()

# ==========================================================
# LOAD BEST MODEL
# ==========================================================

best_model = models.resnet50(
    weights=models.ResNet50_Weights.DEFAULT
)

best_model.fc = nn.Linear(
    best_model.fc.in_features,
    2
)

best_model.load_state_dict(
    torch.load(
        "best_resnet50_model.pth",
        map_location=device
    )
)

best_model = best_model.to(device)

# ==========================================================
# TEST ACCURACY
# ==========================================================

test_accuracy = evaluate(
    best_model,
    test_loader
)

print("\nTest Accuracy =",test_accuracy)

# ==========================================================
# RANDOM CLASSIFIER
# ==========================================================

correct = 0
total = len(test_dataset)

for images,labels in test_loader:

    random_preds = torch.randint(
        0,
        2,
        labels.shape
    )

    correct += (
        random_preds == labels
    ).sum().item()

random_accuracy = correct/total

print("Random Classifier Accuracy =",random_accuracy)

# ==========================================================
# COMPARISON
# ==========================================================

print("\nModel Accuracy :",test_accuracy)
print("Random Accuracy :",random_accuracy)

if test_accuracy > random_accuracy:
    print("ResNet50 performs better than Random Classifier")
else:
    print("Random Classifier performs better")
