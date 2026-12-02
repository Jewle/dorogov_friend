function [K,ErrS]=Gradient_Teaching(P,G,Topology,X,Y,epsilon,gamma,E,R)
% Градиентное обучение быстрого преобразования с выводом графика ошибки
% P,G - основания разрядных переменных для векторов входа и выхода
% Topology - указатель на функцию топологии
% X,Y - обучающее множество
% epsilon - точность в абсолютных единицах
% gamma - коэффициент обучаемости - множитель градиента
% E - число эпох в циклах обучения
% R -число повторений цикла обучения для одного примера
% K - ядра преобразования
% ErrS - ошибки по эпохам цикла обучения
% © А.Ю.Дорогов
D=length(X(:,1)); %число обучающих примеров
K=GetRandomKernels(P,G);%случайна инициализация ядер
for i=1:E
    for m=1:D %перебор примеров в эпохе обучения
        Xm=X(m,:);
        Ym=Y(m,:);
 [K,delta,Error]=Training_OneExample(Topology,K,P,G,Xm,Ym,gamma,epsilon,R);
        ErrEpoch(m)=Error(1); %максимальная ошибка
        plot(Error);
        title(horzcat('Epoch Number=',num2str(i)));
        grid on
        drawnow; %обновление экрана
    end
    ErrS(i)=sum(ErrEpoch(:))/D; %средняя ошибка на один пример
    if ErrS(i)<epsilon
        break % досрочное завершение обучения при достижении заданной точности
    end
end
