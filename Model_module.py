import torch.nn as nn
from transformers import RobertaModel, ViTModel
import torch 

class TextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = RobertaModel.from_pretrained("roberta-base")
    
    def forward(self, inputs):
        outputs = self.model(**inputs)

        return outputs.pooler_output

class VisualEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = ViTModel.from_pretrained("google/vit-base-patch16-224")
    
    def forward(self, inputs):
        outputs = self.model(**inputs)

        return outputs.pooler_output

class Classifier(nn.Module):
    def __init__(self, hidden_size=512, dropout_prob=0.2, n_classes=2):
        super().__init__()
        self.fc1 = nn.Linear(768*2, hidden_size)
        self.dropout = nn.Dropout(dropout_prob)
        self.gelu = nn.GELU()
        self.fc2 = nn.Linear(hidden_size, n_classes)

    def forward(self, inputs):
        x = self.fc1(inputs)
        x = self.gelu(x)
        x = self.dropout(x)
        x = self.fc2(x)

        return x
    
class VQAModel(nn.Module):
    def __init__(self, visual_encoder, text_encoder, classifier):
        super().__init__()
        self.visual_encoder = visual_encoder
        self.text_encoder = text_encoder
        self.classifier = classifier
    
    def forward(self, image, answer):
        visual = self.visual_encoder(image)
        text = self.text_encoder(answer)
        x = torch.cat((visual, text), dim = 1)
        x = self.classifier(x)

        return x
    
    def freeze(self, visual=True, textual=True, classifier=False):
        if visual:
            for param in self.visual_encoder.parameters():
                param.requires_grad = False
        if textual:
            for param in self.text_encoder.parameters():
                param.requires_grad = False
        if classifier:
            for param in self.classifier.parameters():
                param.requires_grad = False
    
    def evaluate(self, dataloader, loss_func):
        self.eval()
        correct = 0
        total = 0
        losses = []
        with torch.no_grad():
            for idx, inputs in enumerate(dataloader):
                images = inputs["image"]
                questions = inputs["question"]
                labels = inputs["label"]
                outputs = self(images, questions)
                loss = loss_func(outputs, labels)
                losses.append(loss.item())
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item() # a boolean tensor then count the number of true values
        loss = sum(losses) / len(losses)
        acc = correct / total

        return loss, acc
    
    def fit(self, train_loader, val_loader, loss_func, optimizer, scheduler, epochs):
        train_losses = []
        val_losses = []
        
        for epoch in range(epochs):
            batch_train_losses = []
            self.train()
            for idx, inputs in enumerate(train_loader):
                images = inputs["image"]
                questions = inputs["question"]
                labels = inputs["label"]

                optimizer.zero_grad()
                outputs = self(images, questions)
                loss = loss_func(outputs, labels)
                loss.backward()
                optimizer.step()
                batch_train_losses.append(loss.item())
            train_loss = sum(batch_train_losses) / len(batch_train_losses)
            train_losses.append(train_loss)

            val_loss, val_acc = self.evaluate(val_loader, loss_func)
            val_losses.append(val_loss)
            

            print(f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

            scheduler.step()

        return train_losses, val_losses

