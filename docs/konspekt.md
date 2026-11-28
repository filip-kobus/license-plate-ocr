# Konspekt -  Filip Kobus 331703
## Temat
OCR – obraz na tekst: Opracowanie algorytmu konwersji skanowanych dokumentów na tekst.
## Cel projektu
Celem projektu jest opracowanie i implementacja klasycznego algorytmu OCR do odczytywania tablic rejestracyjnych oraz sprawdzenie, czy rozwiązanie wyspecjalizowane w wąskiej domenie osiąga skuteczność porównywalną lub wyższą niż ogólnodostępne narzędzia OCR (Tesseract, EasyOCR).
## Dane
Zbiór UFPR-ALPR zawiera 4500 zdjęć brazylijskich samochodów osobowych i motocykli w rozdzielczości 1920×1080, wykonanych trzema różnymi kamerami w ruchu miejskim. Do każdego zdjęcia dołączone są adnotacje: położenie pojazdu, położenie tablicy rejestracyjnej oraz położenie każdego znaku na tablicy wraz z jego wartością. Tablice mają format 3 litery i 4 cyfry (np. AAA-0001).
## Realizacja
1. **Przygotowanie danych:** wycięcie tablic ze zdjęć na podstawie adnotacji i przeskalowanie do stałej wysokości.
2. **Przetwarzanie wstępne:** konwersja do skali szarości, wyrównanie kontrastu, binaryzacja metodą Otsu i odszumianie operacjami morfologicznymi. Wykorzystam do tego biblioteke OpenCV.
3. **Segmentacja znaków:** wydzielenie pojedynczych znaków metodą składowych spójnych z filtracją po rozmiarze i proporcjach, z projekcją pionową jako metodą pomocniczą. Znaki zostaną posortowane od lewej do prawej.
4. **Klasyfikacja znaków:** konwolucyjna sieć neuronowa klasyfikująca znormalizowane obrazy pojedynczych znaków do 36 klas (A–Z, 0–9). Wykorzystam PyTorch.
5. **Postprocessing:** wykorzystanie znanego formatu tablicy (litery na pozycjach 1–3, cyfry na 4–7) do korekty pomyłek między podobnymi znakami (np. O/0, I/1, B/8).
6. **Ewaluacja i porównanie:** zmierzenie skuteczności własnego rozwiązania na zbiorze testowym i porównanie z gotowymi narzędziami: Tesseract i EasyOCR. Metryki: dokładność odczytu całej tablicy, dokładność na poziomie znaku (CER), skuteczność samej segmentacji (względem adnotacji znaków) oraz czas przetwarzania.

