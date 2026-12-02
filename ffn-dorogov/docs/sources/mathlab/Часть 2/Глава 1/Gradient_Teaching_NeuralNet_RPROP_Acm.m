function [W,ErrS]=Gradient_Teaching_NeuralNet_RPROP_Acm(W,T,X,Y,epsilon,gamma,E,Active_Types)
% Градиентное обучение ядерного преобразования с построением функции ошибки
% Алгоритм RPROP с накоплением градиента
% T- массив ячеек, каждая ячейка содержит топологическую матрицу слоя
% X,Y - обучающее множество
% epsilon - точность в абсолютных единицах
% gamma - коэффициент обучаемости - множитель градиента
% E - число эпох в циклах обучения
% W - массив ячеек каждая ячейка содержит слабозаполненную матрицу весов одного слоя
% преобразования. Последняя строка матрицы - веса смещений
% ErrS - ошибки по эпохам цикла обучения
% Active_Types - типы функций активации по слоям
% © А.Ю.Дорогов
[GradientOld,Update_Value] = Init_Update_Value_Gradient(T);
D=length(X(:,1)); %число обучающих примеров
for i=1:E
    Gradient=Init_Gradient(T);
    for m=1:D %перебор примеров в эпохе обучения
        Xm=X(m,:); %входной вектор
        Ym=Y(m,:); %выходной вектор
        [W,delta,Error(m,1),GradientT]=Training_OneExample_NeuralNet_Acm(T,W,Xm,Ym,Active_Types);
        Gradient=Acm_Gradient(Gradient,GradientT);
    end
    [W,Update_Value,Gradient]=Change_Neural_Weights_RPROP(W,Update_Value,Gradient,GradientOld);
    ErrS(i)=max(Error); %оценка ошибки за эпоху
    GradientOld=Gradient;
    title(horzcat('Epoch Number=',num2str(i),' Error=',num2str(ErrS(i)))); %номер обучающего вектора
    drawnow;
    if ErrS(i)<epsilon
        break % досрочное завершение обучения при достижении заданной точности
    end
end

%-------------------------------------------------------------------------
            function [Gradient,Update_Value] = Init_Update_Value_Gradient(T)
%Инициализация начальных значений приращений 
%T - массив ячеек - набор топологических матриц
% Update_Value - корректирующее значение
L=length(T);
Upd=0.1; %начальное значение Update_Value
for m=1:L
    Upd_Value= spones(T{m})*Upd;
    [N,M]=size(Upd_Value);
    Ofs=ones(1,M)*Upd;
    Upd_Value=vertcat(Upd_Value,Ofs);
    Update_Value{m}=Upd_Value;
    Gradient{m}=sparse(N+1,M);
end
    
%-------------------------------------------------------------------------  
                function Gradient=Init_Gradient(T)
%Инициализация градиента
%T - массив ячеек - набор топологических матриц
% Gradient - градиент
L=length(T);
for m=1:L
    [N,M]=size(T{m});
    Gradient{m}=sparse(N+1,M);
end

