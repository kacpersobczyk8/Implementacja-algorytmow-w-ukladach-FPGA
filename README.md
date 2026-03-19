# Implementacja-algorytmow-w-ukladach-FPGA
Implementacja wybranych algorytmów algebry liniowej w układach FPGA z wykorzystaniem biblioteki XBLAS.
Praca dotyczy implementacji wybranych algorytmów algebry liniowej w środowisku FPGA
z wykorzystaniem biblioteki XBLAS oraz platformy Intel oneAPI. Analizie poddano operacje GEMM (mnożenie macierzy) oraz GEMV (mnożenie macierzy przez wektor), stanowiące podstawowe jądra obliczeniowe w obliczeniach numerycznych.

Zaprojektowano dwa warianty potoku GEMM→GEMV: rozwiązanie oparte na bibliotece XBLAS oraz implementację autorską wykorzystującą kanały typu pipe i strukturę blokową 8×8. W pracy omówiono architekturę FPGA, model programowania SYCL oraz zagadnienia związane z przetwarzaniem potokowym i organizacją przepływu danych.

Wydajność obu wariantów porównano z implementacją referencyjną CPU. Pomiary przeprowadzono w trybie FPGA Emulator, co umożliwiło ocenę struktury obliczeń i wpływu przyjętych rozwiązań projektowych na charakter wykonywanych operacji.
