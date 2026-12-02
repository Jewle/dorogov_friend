function [K,delta,Error]=Training_OneExample(Topology,K,P,G,X,Zx,gamma,epsilon,R)
% Обучение перестраиваемого преобразования для одного примера X,Zx 
% P,G - основания разрядных переменных
% K - массив ячеек K{m}{Z}(um,vm) с ядрами
% delta - обобщенные ошибки на входе преобразования 
% X - входной вектор примера
% Zx - целевой вектор примера X
% Y{m} - вектора по слоям
% Topology - указатель на функцию топологии преобразования
% gamma - коэффициент обучаемости
% epsilon - допустимая ошибка обучения
% R - число шагов обучения
% © А.Ю.Дорогов
Error(1)=2*epsilon;
for r=1:R 
    [Y,YM]=Execute_1D_Fast_Transform(K,X,P,G,Topology);
    Error(r)=sum(abs(Y-Zx));
    [K,delta]=BackPropagation(Topology,K,P,G,X,Zx,YM,gamma);
    if Error(r)<epsilon
        break
    end
end
