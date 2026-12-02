function [u,v,Um,Vm,varargout]= invTopology(P,G,m,Z,um,vm,Topology)
%ѕреобразование номера €дра в многоразр€дное представление в слое m дл€ %топологии заданной указателем на функцию Topology
%u,v - многоразр€дные представлени€ компонент топологических слов (с
%разр€дами u{m} и v{m}
%P,G - основани€ разр€дных переменных дл€  представлений u,v
% m - номер сло€
% Um - номер рецептора в слое m 
% Vm - номер аксона в слое m 
% Vi - подмножество индексов переменных v в многоразр€дном номере €дра
% Ui - подмножество индексов переменных u  в многоразр€дном номере €дра
% © ј.ё.ƒорогов
n=length(P);
[Tu,Tv,Tz,Ui,Vi]=feval(Topology,P,G,m);
[z,u,v]=BuildTopologyWord(P,G,Z,Tz);
u{m}=um;
v{m}=vm;
[Zm,Um,Vm]=Get_Kernel_Receptor_Axon_Value(u,v,P,G,m,Topology);
varargout{1}=Ui;
varargout{2}=Vi;
%--------------------------------------------------------------------
function [Zm,Um,Vm]=Get_Kernel_Receptor_Axon_Value(u,v,P,G,m,Topology)
%ѕолучить номер €дра и глобальные номера рецепторов и аксонов в слое m
% TopologyEntity - указатель на функцию топологии
%u,v - номера строк и столбцов в многоосновной системе счислени€
%P,G - основани€ разр€дных переменных дл€  представлений u,v
% m - номер сло€
% Zm - номер €дра соответствующий переменным u,v
% Um - номер рецептора в слое m 
% Vm - номер аксона в слое m 
[Tu,Tv,Tz]=feval(Topology,P,G,m);
Um=GetTopologyWord_Value(u,v,P,G,Tu);
Vm=GetTopologyWord_Value(u,v,P,G,Tv);
Zm=GetTopologyWord_Value(u,v,P,G,Tz);
