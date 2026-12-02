function [W,delta,Error]=Training_OneExample_NeuralNet(T,W,X,Zx,gamma,epsilon,Rp,Active_Types)
% Обучение нейронной сети на одном примере
% W - массив ячеек каждая ячейка содержит матрицу весов слоя
% delta - обобщенные ошибки на входе преобразования 
% X - входной вектор примера
% Zx - целевой вектор примера X
% Y{m} - выходные вектора по слоям преобразования
% T - массив ячеек, каждая ячейка содержит топологическую матрицу слоя
% gamma - коэффициент обучаемости
% epsilon - допустимая ошибка обучения
% Rp - число шагов обучения
% Active_Types - типы функций активации по слоям
% © А.Ю.Дорогов
Error(1)=2*epsilon;
for r=1:Rp 
    [Y,YM,dF]=Execute_Layer_NeuralNet(W,X, Active_Types); %преобразование вектора X в вектор Y
    Error(r)=max(abs(Y-Zx)); %ошибка обучения
    [W,delta]=BackPropagation_NeuralNet(W,T,X,Zx,YM,gamma,dF); %обратное распространение ошибки с коррекцией весов
    if Error(r)<epsilon
        break
    end
end
