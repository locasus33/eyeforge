import requests

def fuzz_directory(url_objetivo, archivo_wordlist):
    if not url_objetivo.endswith('/'):
        url_objetivo += '/'

    try:
        with open(archivo_wordlist, 'r') as file:
            wordlist = file.read().splitlines()
    except FileNotFoundError:
        print(f"Error: El archivo {archivo_wordlist} no existe.")
        return

    print(f"--- Iniciando fuzzing en {url_objetivo} ---")

    resultados_encontrados = 0

    for path in wordlist:
        target = f"{url_objetivo}{path}"
        try:
            response = requests.get(target, timeout=2)

            if response.status_code == 200:
                print(f"[+] Encontrado: {target} (200 OK)")
                resultados_encontrados += 1
            elif response.status_code == 403:
                print(f"[!] Prohibido: {target} (403 Forbidden)")
                resultados_encontrados += 1

        except requests.exceptions.RequestException:
            continue

    if resultados_encontrados == 0:
        print("[-] No se encontró ningún directorio o archivo accesible con la wordlist actual.")

    print("--- Proceso finalizado ---")

url_target = "http://www.fahrschule-weber.org"
ruta_diccionario = r"C:\Users\dylha\PycharmProjects\KIsuit\wordlist.txt"

fuzz_directory(url_target, ruta_diccionario)