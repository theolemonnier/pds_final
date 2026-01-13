from . import config
from . import utils

from . import StrongSORT


# #Affichez ce que StrongSORT contient (ce qui est potentiellement importé par *)
# print("\n--- Contenu Public du Module StrongSORT ---")

# # 1. Vérifier __all__ (le plus précis)
# if hasattr(StrongSORT, '__all__'):
#     print(f"Liste __all__ (Total: {len(StrongSORT.__all__)} noms):")
#     for name in StrongSORT.__all__:
#         print(f"  - {name}")
# else:
#     # 2. Sinon, lister les attributs publics (ceux qui ne commencent pas par '_')
#     public_names = [name for name in dir(StrongSORT) if not name.startswith('_')]
#     print(f"Attributs Publics (Total: {len(public_names)} noms):")
#     for name in public_names:
#         print(f"  - {name}")

# print("------------------------------------------\n")

# # L'importation originale, pour que le reste du programme fonctionne comme prévu
# from .StrongSORT import * 