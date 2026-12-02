function [Fout,Factor]=Get_Fractal_Factor(Finp,Filter,m)
% получить набор нормированных компонентов одного множителя фрактального разложения функции
% Finp - функция в многомерном представлении
% Filter - указатель на функцию фрактальной фильтрации
% m - масштабный уровень фильтра
% Fout - выходная функция (выход фрактального фильтра)
% Factor - набор компонентов фрактального разложения функции (многомерный
% массив подобный Finp
% © А.Ю.Дорогов
G=size(Finp);
ind=find(G~=1);
G=G(ind);
k=length(G);
Fout=feval(Filter,Finp,m); %фрактальная фильтрация
avs=setdiff([1:k],m); %множество варьируемых разрядных переменных
Ga=G(avs);
for V=1:prod(Ga)
    if ~isempty(avs)
        [v{avs}]=ind2sub(Ga,V); %поразрядное представление номера V
    end
    v{m}=':';
    f=squeeze(Finp(v{1:k}));
    nrm=norm(f); %норма фрактального множителя
    if abs(Fout(v{avs}))<10e-4 & nrm<10e-4 %цензурирование нулей
        f=zeros(size(f));
        f(1)=1;
    elseif abs(Fout(v{avs}))<10e-4
        if ~isempty(avs)
            Fout(v{avs})=1;
        else
            Fout=1;
        end
    else
        f=f/Fout(v{avs});
    end
    Factor(v{1:k})=f; %формирование компоненты фрактального множителя
%    Factor(v{1:k})=f/norm(f); %нормирование фрактального множителя
%    Fout(v{avs})=Fout(v{avs})*norm(f); %коррекция результата фильтрации 
end
