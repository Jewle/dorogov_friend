function [Update_Value,Gradient,dW]=RPROP_Algorithm(Update_Value,Gradient,GradientOld)
%Функция коррекции приращений весов по алгоритму PROP 
% Update_Value - корректирующее значение
% Gradient - градиент текущей эпохи
% GradientOld - градиент предыдущей эпохи
% dW - приращение веса
% © А.Ю.Дорогов
uMax=50; %Ограничение корректирующего значения сверху
uMin=0.000001; %Ограничение корректирующего значения снизу
nUplus=1.2; %Фактор увеличения корректирующего значения
nUminus=0.5; %Фактор уменьшения корректирующего значения
[N,M]=size(Update_Value);
dW=sparse(N,M);
Sign=sign(Gradient.*GradientOld); %выделение знака 
[I,J]=find(Sign>0);
    Update_Value(I,J)=Update_Value(I,J)*nUplus;
    Update_Value(I,J)=min(Update_Value(I,J),uMax);
    dW(I,J)=-sign(Gradient(I,J)).*Update_Value(I,J);
[I,J]=find(Sign<0);
    Update_Value(I,J)=Update_Value(I,J)*nUminus+spones(Update_Value(I,J))*uMin;
    Gradient(I,J)=0;
[I,J]=find(Sign==0);
   dW(I,J)=-sign(Gradient(I,J)).*Update_Value(I,J);
