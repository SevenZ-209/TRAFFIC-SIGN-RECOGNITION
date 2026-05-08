import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

df = pd.read_csv('../outputs/test_results_cache.csv')
sign_df = pd.read_csv('../input/german_traffic_sign/GTSRB/Final_Training/signnames.csv')
class_names = sign_df['SignName'].values

cm = confusion_matrix(df['true_label'], df['pred_label'])

plt.figure(figsize=(25, 20))
sns.set(font_scale=0.9)

sns.heatmap(cm, annot=False, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)

plt.xlabel('Predicted Labels', fontsize=16, fontweight='bold')
plt.ylabel('True Labels', fontsize=16, fontweight='bold')
plt.title('Confusion Matrix - German Traffic Sign Recognition', fontsize=22, pad=20)
plt.xticks(rotation=90)
plt.tight_layout()

plt.savefig('../outputs/confusion_matrix.png', dpi=300)
plt.show()
