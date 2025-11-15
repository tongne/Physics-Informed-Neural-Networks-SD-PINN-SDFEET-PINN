import pandas as pd
import matplotlib.pyplot as plt


# Étape 1: Lire les données à partir du fichier
data = pd.read_csv('losses500000.txt', sep='\s+') # boundary data

# Étape 2: Extraire les données
x = data['epoch']
y1 = data['loss']
y2 = data['lossTemp']
y3 = data['lossInit']
y4 = data['lossInlet']
y5 = data['lossOutlet']
y6 = data['lossWall']

# Étape 3: Créer le plot avec plusieurs courbes
#plt.figure(figsize=(10, 6))
plt.plot(x, y1, label='Loss')
plt.plot(x, y2, label=r'$Loss_{pde}$')
plt.plot(x, y3, label=r'$Loss_{ic}$')
plt.plot(x, y4, label=r'$Loss_{in}$')
plt.plot(x, y5, label=r'$Loss_{out}$')
plt.plot(x, y6, label=r'$Loss_{wall}$')
plt.rcParams['font.size'] = 14
# Étape 4: Configurer l'axe x en entiers
plt.xticks(range(0, int(max(x)) + 10000, 100000))

# Étape 5: Ajuster l'axe y automatiquement
plt.yticks()  # Laisser Matplotlib gérer automatiquement les ticks de l'axe y

# Ajouter des étiquettes, un titre et une légende
plt.xlabel('Epoch')
plt.ylabel("Loss functions")
plt.legend()
plt.savefig('losses_massflow_norm.png', dpi=300, bbox_inches='tight', transparent=True)
# Afficher le plot
#plt.grid(True)
plt.show()

