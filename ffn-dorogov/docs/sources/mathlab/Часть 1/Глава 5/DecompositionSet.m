function [MultFactorX,MultFactorY]=DecompositionSet(X,Y,P,G,Filter)
%Выполнить мультипликативную декомпозицию входных и выходных векторов-строк
% матриц X,Y
% X - входные вектора-строки
% Y - выходные вектора-строки
% P,G - размерности ядер
% Filter -указатель на функцию фильтра
% MultFactorX,MultFactorY множители фрактального произведения
% © А.Ю.Дорогов 
n=length(P);
N=prod(P); %число строк в матрице преобразования
M=prod(G); %число столбцов в матрице преобразования
for k=1:N
    Finp=reshape(X(k,:),P);
    MultFactorX{k}=MultiplDecomposition(Finp,Filter,'low');
end
for k=1:M
    Finp=reshape(Y(k,:),G);
    MultFactorY{k}=MultiplDecomposition(Finp,Filter,'high');
end
 
% --------------------------------------------------------------------
 function MultFactor=MultiplDecomposition(Finp,Filter,Order)
 %построить мультипликативное разложение функции
 %Finp - функция в многомерном представлении
 % Filter - указатель на функцию фильтра
 %Order= 'low' - фрактальный фильтр нижнего порядка, 'high' - фрактальный
 %фильтр высшего порядка
G=size(Finp);
n=length(G);
if  strcmp(Order,'low')
    m=1; % порядок фильтра
    for k=1:n
        [Fout,MultFactor{k}]=Get_Fractal_Factor(Finp,Filter,m);
        Finp=Fout;
    end
    MultFactor{n}=MultFactor{n}*Fout; %коррекция последнего фрактального множителя
elseif strcmp(Order,'high')
    for k=n:-1:1
        m=k; % порядок фильтра
        [Fout,MultFactor{k}]=Get_Fractal_Factor(Finp,Filter,m);
        Finp=Fout;
    end
    MultFactor{1}=MultFactor{1}*Fout; %коррекция последнего фрактального множителя
end
