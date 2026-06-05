import os
import sys

def main():
    while True:
        print("\n" + "="*60)
        print("  MENÚ PRINCIPAL - EJERCICIOS DE MACHINE LEARNING")
        print("="*60)
        print(" 1. Predicción de notas (Regresión Lineal)")
        print(" 2. Abandono de clientes / Churn (Regresión Logística)")
        print(" 3. Predicción de ventas (Regresión Lineal)")
        print(" 4. Detección de fraude (Regresión Logística + SMOTE)")
        print(" 5. Segmentación de clientes (K-Means)")
        print(" 6. Recomendación de productos (Regresión Logística)")
        print(" 7. Predicción de temperatura (Regresión Lineal)")
        print(" 8. Clasificación de correos / Spam (Regresión Logística)")
        print(" 9. Análisis de sentimiento (Regresión Logística Multinomial)")
        print("10. Predicción de tráfico (Regresión Lineal)")
        print("11. Predicción de enfermedades / Diabetes (Reg. Logística)")
        print("12. Clasificación de imágenes (Regresión Logística)")
        print("13. Predicción de precios de vivienda (Regresión Lineal)")
        print("14. Detección de anomalías en sensores (Regresión Logística)")
        print("15. Predicción de consumo eléctrico (Regresión Lineal)")
        print("16. Clasificación de estudiantes (Regresión Logística)")
        print("17. Predicción de demanda de producto (Regresión Lineal)")
        print("18. Análisis de redes sociales / Alcance (Regresión Lineal)")
        print("19. Predicción de rendimiento laboral (Regresión Lineal)")
        print("20. Predicción de éxito académico (Regresión Logística)")
        print(" 0. Salir")
        print("="*60)
        
        opcion = input("Elige una opción (0-20): ")
        
        if opcion == '0':
            print("Saliendo del programa...")
            break
        elif opcion.isdigit() and 1 <= int(opcion) <= 20:
            script_name = f"problema_{opcion}.py"
            # Note: I noticed problem 4 had a space " problema_4.py" in one event,
            # Let's handle normal names.
            if os.path.exists(script_name):
                print(f"\nEjecutando {script_name}...\n" + "-"*50)
                os.system(f"{sys.executable} {script_name}")
                print("-"*50 + f"\nFin de la ejecución de {script_name}")
            elif os.path.exists(f" {script_name}"): # Fallback in case of leading space
                print(f"\nEjecutando  {script_name}...\n" + "-"*50)
                os.system(f'{sys.executable} " {script_name}"')
                print("-"*50 + f"\nFin de la ejecución de  {script_name}")
            else:
                print(f"\n[Error] El archivo {script_name} no existe.")
        else:
            print("\n[Error] Opción no válida. Por favor, intenta de nuevo.")

if __name__ == "__main__":
    main()
