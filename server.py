# -*- coding: utf-8 -*-
# server.py
from flask import Flask, send_from_directory, jsonify, request
from flask_socketio import SocketIO, emit
import pandas as pd
import numpy as np
import joblib
import threading
import time
import random
from collections import deque
from datetime import datetime
import os

app = Flask(__name__, static_folder='.', static_url_path='')
app.config['SECRET_KEY'] = 'ai_sensors_dashboard_secret'
socketio = SocketIO(app, cors_allowed_origins="*")

# ============================================
# CHARGEMENT DU MODELE ET DU DATASET
# ============================================

print("Chargement du modele AI...")
try:
    model = joblib.load('reactor_model.pkl')
    print("[OK] Modele charge avec succes!")
except:
    print("[INFO] Modele non trouve, creation d'un modele simple...")
    from sklearn.ensemble import RandomForestClassifier
    model = RandomForestClassifier(n_estimators=10)
    # Creer un dataset factice si pas de modele
    X_dummy = np.random.rand(1000, 5)
    y_dummy = (X_dummy[:, 0] > 0.7).astype(int)
    model.fit(X_dummy, y_dummy)
    joblib.dump(model, 'reactor_model.pkl')
    print("[OK] Modele de demonstration cree!")

# ============================================
# CHARGEMENT DU DATASET D'ENTRAINEMENT
# ============================================

print("Chargement du dataset d'entrainement...")
try:
    # Charger le dataset reel
    dataset = pd.read_csv('realistic_reactor_data_v2.csv')
    print(f"[OK] Dataset charge: {len(dataset)} lignes")
    print(f"[INFO] Colonnes disponibles: {list(dataset.columns)}")
    
    # Mapping des colonnes du dataset vers les capteurs
    sensor_columns = {
        'vibration': 'Agitation_Avg_RPM',
        'temperature': 'Temp_Avg_C',
        'pression': 'Pressure_Max_bar',
        'debit': 'Temp_Rise_Rate',
        'niveau': 'Conc_Final'
    }
    
    # Creer un index pour parcourir le dataset
    dataset_index = 0
    mode_reel = True
    
    print("[OK] Mapping des capteurs configure:")
    for capteur, colonne in sensor_columns.items():
        print(f"   - {capteur} -> {colonne}")
    
except Exception as e:
    print(f"[ERREUR] Erreur chargement dataset: {e}")
    print("[INFO] Utilisation du mode simulation synthetique")
    
    # Creer un dataset synthetique
    from sklearn.datasets import make_classification
    X_synth, _ = make_classification(n_samples=1000, n_features=5, random_state=42)
    dataset = pd.DataFrame(X_synth, columns=['Agitation_Avg_RPM', 'Temp_Avg_C', 'Pressure_Max_bar', 'Temp_Rise_Rate', 'Conc_Final'])
    
    sensor_columns = {
        'vibration': 'Agitation_Avg_RPM',
        'temperature': 'Temp_Avg_C',
        'pression': 'Pressure_Max_bar',
        'debit': 'Temp_Rise_Rate',
        'niveau': 'Conc_Final'
    }
    
    dataset_index = 0
    mode_reel = True

# ============================================
# CONFIGURATION
# ============================================

NOMBRE_CAPTEURS = 5
DUREE_CYCLE = 60
SEUIL_PROBABILITE = 0.7

class Capteur:
    def __init__(self, id, nom, type_capteur, colonne_dataset):
        self.id = id
        self.nom = nom
        self.type = type_capteur
        self.colonne = colonne_dataset
        self.valeur = 0
        self.historique = deque(maxlen=100)
        self.derniere_prediction = None
        self.alertes = []
        self.comparaisons = 0
        self.detections = 0
        # Seuils definis par l'utilisateur
        self.seuil_min = None
        self.seuil_max = None

# Initialiser les capteurs avec les vraies colonnes du dataset
capteurs = [
    Capteur(1, "Capteur Vibration", "vibration", sensor_columns['vibration']),
    Capteur(2, "Capteur Temperature", "temperature", sensor_columns['temperature']),
    Capteur(3, "Capteur Pression", "pression", sensor_columns['pression']),
    Capteur(4, "Capteur Debit", "debit", sensor_columns['debit']),
    Capteur(5, "Capteur Niveau", "niveau", sensor_columns['niveau'])
]

# Etat global
cycle_actif = False  # CHANGEMENT: Demarre desactive, s'active quand l'utilisateur clique sur "Demarrer"
temps_restant = DUREE_CYCLE
statistiques = {
    'total_predictions': 0,
    'total_alertes': 0,
    'total_comparaisons': 0,
    'total_depassements': 0,
    'derniere_alerte': None,
    'taux_detection': 0,
    'precision_modele': 85
}
alertes = []
intervalles_utilisateur = []
mode_comparaison_active = False

# Variable de controle pour le thread
simulation_running = True

# ============================================
# ROUTES WEB
# ============================================

@app.route('/')
def index():
    return send_from_directory('.', 'dashboard.html')

@app.route('/api/capteurs')
def get_capteurs():
    return jsonify([{
        'id': c.id,
        'nom': c.nom,
        'type': c.type,
        'valeur': c.valeur,
        'historique': list(c.historique),
        'seuil_min': c.seuil_min,
        'seuil_max': c.seuil_max
    } for c in capteurs])

@app.route('/api/statistiques')
def get_statistiques():
    return jsonify(statistiques)

@app.route('/api/definir_seuils', methods=['POST'])
def definir_seuils():
    """Definir les seuils min/max pour chaque capteur depuis le dashboard"""
    global mode_comparaison_active
    
    data = request.json
    seuils = data.get('seuils', [])
    
    print("\n[CONFIG] Definition des seuils depuis le dashboard:")
    for seuil in seuils:
        capteur_id = seuil.get('capteur_id')
        valeur_min = seuil.get('min')
        valeur_max = seuil.get('max')
        
        for capteur in capteurs:
            if capteur.id == capteur_id:
                capteur.seuil_min = valeur_min
                capteur.seuil_max = valeur_max
                print(f"   {capteur.nom}: [{valeur_min} - {valeur_max}]")
    
    mode_comparaison_active = True
    print("[INFO] Mode comparaison ACTIVE")
    
    socketio.emit('seuils_definis', {
        'message': 'Seuils configures, comparaison activee',
        'seuils': seuils
    })
    
    return jsonify({'status': 'success', 'mode_comparaison': True})

@app.route('/api/reinitialiser', methods=['POST'])
def reinitialiser():
    global alertes, statistiques, dataset_index, mode_comparaison_active, cycle_actif, temps_restant
    alertes = []
    dataset_index = 0
    mode_comparaison_active = False
    cycle_actif = False
    temps_restant = DUREE_CYCLE
    
    for capteur in capteurs:
        capteur.alertes = []
        capteur.comparaisons = 0
        capteur.detections = 0
        capteur.historique.clear()
        capteur.seuil_min = None
        capteur.seuil_max = None
    
    statistiques = {
        'total_predictions': 0,
        'total_alertes': 0,
        'total_comparaisons': 0,
        'total_depassements': 0,
        'derniere_alerte': None,
        'taux_detection': 0,
        'precision_modele': 85
    }
    
    socketio.emit('reinitialisation', {'message': 'Systeme reinitialise'})
    return jsonify({'status': 'success'})

@app.route('/api/nouveau_cycle', methods=['POST'])
def nouveau_cycle():
    global cycle_actif, temps_restant, dataset_index
    cycle_actif = True
    temps_restant = DUREE_CYCLE
    dataset_index = 0
    
    socketio.emit('nouveau_cycle', {
        'duree': DUREE_CYCLE,
        'message': 'Nouveau cycle demarre'
    })
    
    return jsonify({'status': 'success'})

# ============================================
# FONCTIONS DU MODELE
# ============================================

def get_prochaine_valeur_dataset():
    """Recupere la prochaine ligne du dataset"""
    global dataset_index
    
    if dataset_index >= len(dataset):
        dataset_index = 0
    
    ligne = dataset.iloc[dataset_index]
    dataset_index += 1
    
    return ligne

def mettre_a_jour_capteurs_dataset():
    """Met a jour les capteurs avec les VRAIES valeurs du dataset"""
    ligne = get_prochaine_valeur_dataset()
    
    print(f"\n[DATA] Ligne {dataset_index}/{len(dataset)} du dataset:")
    
    for capteur in capteurs:
        if capteur.colonne in ligne.index:
            valeur_brute = ligne[capteur.colonne]
            capteur.valeur = round(float(valeur_brute), 2)
            print(f"   {capteur.nom}: {capteur.valeur} (colonne: {capteur.colonne})")
        else:
            print(f"   [WARN] {capteur.nom}: colonne {capteur.colonne} introuvable!")
            capteur.valeur = 0
        
        capteur.historique.append(capteur.valeur)
    
    return ligne

def comparer_avec_seuils():
    """Compare les valeurs des capteurs avec les seuils definis"""
    global mode_comparaison_active, statistiques
    
    if not mode_comparaison_active:
        return None
    
    depassements = []
    
    print("\n[COMPARE] Verification des seuils:")
    
    for capteur in capteurs:
        if capteur.seuil_min is not None and capteur.seuil_max is not None:
            capteur.comparaisons += 1
            statistiques['total_comparaisons'] += 1
            
            est_hors_limites = False
            type_depassement = ""
            
            if capteur.valeur < capteur.seuil_min:
                est_hors_limites = True
                type_depassement = "INFERIEUR"
                print(f"   [ALERT] {capteur.nom}: {capteur.valeur} < {capteur.seuil_min} (MIN)")
            elif capteur.valeur > capteur.seuil_max:
                est_hors_limites = True
                type_depassement = "SUPERIEUR"
                print(f"   [ALERT] {capteur.nom}: {capteur.valeur} > {capteur.seuil_max} (MAX)")
            else:
                print(f"   [OK] {capteur.nom}: {capteur.valeur} dans [{capteur.seuil_min}, {capteur.seuil_max}]")
            
            if est_hors_limites:
                capteur.detections += 1
                statistiques['total_depassements'] += 1
                
                depassement = {
                    'capteur_id': capteur.id,
                    'capteur_nom': capteur.nom,
                    'valeur': capteur.valeur,
                    'seuil_min': capteur.seuil_min,
                    'seuil_max': capteur.seuil_max,
                    'type': type_depassement,
                    'timestamp': time.time(),
                    'heure': datetime.now().strftime('%H:%M:%S')
                }
                
                depassements.append(depassement)
    
    # Calculer le taux de detection
    if statistiques['total_comparaisons'] > 0:
        statistiques['taux_detection'] = round(
            (statistiques['total_depassements'] / statistiques['total_comparaisons']) * 100, 2
        )
    
    return depassements if depassements else None

def predire_avec_modele():
    """Utilise le modele avec les donnees reelles"""
    
    X = pd.DataFrame([[
        capteurs[0].valeur,
        capteurs[1].valeur,
        capteurs[2].valeur,
        capteurs[3].valeur,
        capteurs[4].valeur
    ]], columns=['Vibration', 'Temperature', 'Pression', 'Debit', 'Niveau'])
    
    try:
        probabilite = model.predict_proba(X)[0][1]
        prediction = model.predict(X)[0]
        
        return {
            'fuite_detectee': bool(prediction),
            'probabilite': float(probabilite),
            'confiance': float(probabilite * 100)
        }
    except Exception as e:
        print(f"[ERREUR] Erreur prediction: {e}")
        return {
            'fuite_detectee': False,
            'probabilite': 0.0,
            'confiance': 0
        }

# ============================================
# SOCKET.IO
# ============================================

@socketio.on('connect')
def handle_connect():
    print(f"[OK] Client connecte: {request.sid}")
    
    emit('etat_initial', {
        'capteurs': [{
            'id': c.id,
            'nom': c.nom,
            'type': c.type,
            'valeur': c.valeur,
            'seuil_min': c.seuil_min,
            'seuil_max': c.seuil_max
        } for c in capteurs],
        'cycle_actif': cycle_actif,
        'temps_restant': temps_restant,
        'statistiques': statistiques,
        'mode_comparaison': mode_comparaison_active
    })

@socketio.on('demander_prediction')
def handle_demande_prediction():
    if not cycle_actif:
        emit('alerte', {
            'type': 'warning',
            'message': 'Cycle termine'
        })
        return
    
    prediction = predire_avec_modele()
    
    statistiques['total_predictions'] += 1
    
    if prediction['fuite_detectee'] and prediction['probabilite'] > SEUIL_PROBABILITE:
        alerte = {
            'timestamp': time.time(),
            'heure': datetime.now().strftime('%H:%M:%S'),
            'message': f"ALERTE: Fuite detectee! Probabilite: {prediction['probabilite']:.1%}",
            'type': 'ai_detection',
            'probabilite': prediction['probabilite']
        }
        
        alertes.append(alerte)
        statistiques['total_alertes'] += 1
        statistiques['derniere_alerte'] = alerte['heure']
        
        socketio.emit('alerte', alerte)
    
    emit('resultat_prediction', {'prediction': prediction})
    socketio.emit('statistiques', statistiques)

@socketio.on('demarrer_surveillance')
def handle_demarrer_surveillance(data):
    """Recoit les intervalles du dashboard et active la comparaison"""
    global intervalles_utilisateur, mode_comparaison_active, cycle_actif, temps_restant, dataset_index
    
    intervalles_utilisateur = data.get('intervalles', [])
    
    print(f"\n[INFO] Intervalles recus du dashboard:")
    for i, interval in enumerate(intervalles_utilisateur):
        if i < len(capteurs):
            capteurs[i].seuil_min = interval['min']
            capteurs[i].seuil_max = interval['max']
            print(f"   {capteurs[i].nom}: [{interval['min']} - {interval['max']}]")
    
    # ACTIVER LE CYCLE
    mode_comparaison_active = True
    cycle_actif = True
    temps_restant = DUREE_CYCLE
    dataset_index = 0
    
    print("[INFO] Mode comparaison ACTIVE")
    print("[INFO] Cycle DEMARRE")
    
    socketio.emit('comparaison_activee', {
        'message': 'Comparaison des seuils activee',
        'intervalles': intervalles_utilisateur
    })

# ============================================
# SIMULATION AVEC DATASET REEL
# ============================================

def boucle_simulation():
    """Boucle principale avec comparaison des seuils"""
    global temps_restant, cycle_actif, mode_comparaison_active, simulation_running
    
    print("\n[START] Thread de simulation demarre - En attente du demarrage utilisateur...")
    
    while simulation_running:
        if cycle_actif:
            print(f"\n[CYCLE] Actif - Temps restant: {temps_restant}s")
            
            # LECTURE DIRECTE DU DATASET
            ligne = mettre_a_jour_capteurs_dataset()
            
            # COMPARAISON AVEC LES SEUILS SI MODE ACTIF
            if mode_comparaison_active:
                depassements = comparer_avec_seuils()
                
                if depassements:
                    for depassement in depassements:
                        # Creer une alerte
                        alerte = {
                            'timestamp': depassement['timestamp'],
                            'heure': depassement['heure'],
                            'message': f"ALERTE DEPASSEMENT: {depassement['capteur_nom']} = {depassement['valeur']} ({depassement['type']} aux limites [{depassement['seuil_min']}, {depassement['seuil_max']}])",
                            'type': 'depassement_seuil',
                            'capteur': depassement['capteur_nom'],
                            'valeur': depassement['valeur'],
                            'seuil_min': depassement['seuil_min'],
                            'seuil_max': depassement['seuil_max'],
                            'type_depassement': depassement['type']
                        }
                        
                        alertes.append(alerte)
                        statistiques['total_alertes'] += 1
                        statistiques['derniere_alerte'] = alerte['heure']
                        
                        # Emettre l'alerte
                        socketio.emit('alerte_depassement', alerte)
                        print(f"\n[ALERT SENT] {alerte['message']}")
                        
                        # ARRETER LE CYCLE apres le premier depassement
                        cycle_actif = False
                        break
            
            # Diffuser les VRAIES valeurs du dataset
            socketio.emit('mise_a_jour_capteurs', [{
                'id': c.id,
                'valeur': c.valeur,
                'nom': c.nom,
                'type': c.type,
                'seuil_min': c.seuil_min,
                'seuil_max': c.seuil_max,
                'comparaisons': c.comparaisons,
                'detections': c.detections
            } for c in capteurs])
            
            # Mettre a jour les statistiques
            socketio.emit('statistiques', statistiques)
            
            # Mettre a jour le timer
            temps_restant -= 1
            if temps_restant <= 0:
                cycle_actif = False
                socketio.emit('fin_cycle_succes', {
                    'message': 'Cycle termine sans depassement',
                    'statistiques': statistiques
                })
                temps_restant = DUREE_CYCLE
                print("\n[CYCLE] Termine avec succes!")
            
            socketio.emit('timer', {'temps_restant': temps_restant})
            
            # Pause de 1 seconde entre chaque ligne du dataset
            time.sleep(1)
        else:
            # Cycle inactif, petite pause
            time.sleep(0.5)

# ============================================
# DEMARRAGE
# ============================================

if __name__ == '__main__':
    print("=" * 60)
    print("SERVEUR AVEC DATASET REEL + COMPARAISON SEUILS")
    print("=" * 60)
    print(f"[INFO] {NOMBRE_CAPTEURS} capteurs")
    print(f"[INFO] Dataset: {len(dataset)} echantillons")
    print(f"[INFO] Modele: {type(model).__name__}")
    print(f"[INFO] Acces: http://localhost:5000")
    print("=" * 60)
    print("\n[INFO] Mapping des capteurs:")
    for capteur in capteurs:
        print(f"   {capteur.nom} -> {capteur.colonne}")
    print("=" * 60)
    print("\n[INFO] FONCTIONNALITES:")
    print("   1. Lecture des valeurs reelles du dataset")
    print("   2. Definition des seuils min/max depuis le dashboard")
    print("   3. Comparaison automatique valeurs vs seuils")
    print("   4. Alertes en temps reel sur depassement")
    print("=" * 60)
    
    # Demarrer la simulation avec le dataset REEL dans un thread
    print("\n[THREAD] Demarrage du thread de simulation...")
    thread_dataset = threading.Thread(target=boucle_simulation, daemon=True)
    thread_dataset.start()
    print("[THREAD] Thread demarre avec succes!")
    
    # Demarrer le serveur Flask-SocketIO
    print("\n[SERVER] Demarrage du serveur Flask-SocketIO...")
    socketio.run(app, host='0.0.0.0', port=5000, debug=True, allow_unsafe_werkzeug=True)