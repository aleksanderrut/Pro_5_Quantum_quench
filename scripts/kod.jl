using SparseArrays
using LinearAlgebra
using DelimitedFiles
using SparseArrays

# Generowanie bazy XXZ
function gen_baza_xxz(L::Int; mag=:all)
    # Rozmiar bazy w zależności od trybu
    rozmiar_pelnej_bazy = 1 << L # przesówanie bitowe jedynki w lewo o L mijesc
    if mag == :all
        liczba_stanow = rozmiar_pelnej_bazy
        sektory = 0:L #sektor zdefiniowany przez liczbę N_up w nim
    elseif mag isa Real
        N_up = L/2 + mag # N_up = (N_up+N_down)/2 + (N_up - N_down)/2 
        N_up = Int(N_up) # tka dla pewność
        liczba_stanow = binomial(L, N_up)
        sektory = N_up:N_up #sektor zdefiniowany prz liczbę N_up w nim np.3:3 -> 3
    end
    # Tworzenie baz z uwzgledeniem sektorów magnetyzacji
    baza_int = zeros(Int, liczba_stanow)
    i = 1 # bo Julia
    for N_up_sektor in sektory
        for state in 0:(rozmiar_pelnej_bazy - 1)
            if count_ones(state) == N_up_sektor
                baza_int[i] = state
                i = i + 1
            end
        end
    end
    # Odwzorowanie odworotne stan -> indeks w bazie, zapisanw jako słownik
    indeks_odwrotny = Dict{Int, Int}() # typ słownik w juli
    for (i, state) in enumerate(baza_int)
        indeks_odwrotny[state] = i
    end
    println("LICZBA STANOW: ")
    println(liczba_stanow)
    # Zamiana bazy na zapis binarny
    baza_bit = [string(state, base=2, pad=L) for state in baza_int]
    return baza_int, baza_bit, indeks_odwrotny
end

# Generowanie ham XXZ
function gen_ham_xxz(L::Int, J::Real, Delta::Real, PBC::Bool, baza_int::Vector{Int}, indeks_odwrotny::Dict{Int, Int})
    #tworzenie macierzy Hamiltonianu
    ile_stanow = length(baza_int)
    H = zeros(Float64, ile_stanow, ile_stanow)

    # Liczba połączeń między sąsiednimi spinami
    liczba_polaczen = L - 1
    if PBC == true && L > 2
        liczba_polaczen += 1
    end

    #pętla po stanch
    for i in 1:length(baza_int)
        state = baza_int[i]
        #pętla po możliwych przeskokach
        for bit_s in 0:(liczba_polaczen - 1)
            #struktura poąłczeń (dla PBC ostatni łączy się z pierwszym)
            if bit_s == L - 1 
                bit_t = 0
            else
                bit_t = bit_s + 1
            end
            #odczyt spinów z uzyciem bitowego and (bit&1) 0 = down, 1 = up
            spin_s = (state >> bit_s) & 1
            spin_t = (state >> bit_t) & 1

            # CZĘŚĆ DIAGONALNA
            if spin_s == spin_t
                H[i, i] += (J*Delta)/4
            else
                H[i, i] -= (J*Delta)/4
            end
            # CZĘŚĆ POZADIAGONALNA
            if spin_s != spin_t
                # Zamiana dwóch spinów przez XOR - ⊻ a to | - to or
                new_state = state ⊻ ((1 << bit_s) | (1 << bit_t))
                new_index = indeks_odwrotny[new_state] # Indeks nowego stanu w bazie
                H[new_index, i] += J / 2
            end
        end
    end
    return H
end

# Operatory lokalne Sz w bazie Hamiltonianu
function gen_Sz_diag(L::Int, baza_int)
    ile_stanow = length(baza_int)
    # Wiersze = pozycje spinów; Kolumny = stany bazowe
    Sz_diag = zeros(Float64, L, ile_stanow)
    for (k, state) in enumerate(baza_int)
        for site in 1:L
            spin = (state >> (site - 1)) & 1
            if spin == 1
                Sz_diag[site, k] = 0.5
            else
                Sz_diag[site, k] = -0.5
            end
        end
    end
    return Sz_diag
end

# Generowanie perturbacji
function gen_perturbacja(L::Int, q::Real, h::Real, Sz_diag)
    ile_stanow = size(Sz_diag, 2)
    perturbacja_diag = zeros(Float64, ile_stanow) # perturbacja wchodzi tylko na diagonali
    for k in 1:ile_stanow
        for site in 1:L
            perturbacja_diag[k] += h * cos(q * site) * Sz_diag[site, k]
        end
    end
    return perturbacja_diag
end

# Petrubacja + Hamiltoanian
function gen_ham_perturbowany(H_S, perturbacja_diag)
    H_P = copy(H_S)
    for k in eachindex(perturbacja_diag)
        H_P[k, k] += perturbacja_diag[k]
    end
    return H_P
end

# Zapis do pliku .data
function save_data(data, filename)
    folder = raw"C:\Users\aleks\Desktop\PWR\Numeryczne metody badania układów kwantowych\Pro_5_Quantum_quench\data"
    filename *= ".data"
    filepath = joinpath(folder, filename)
    writedlm(filepath, data)
    println("Zapisano do pliku:")
    println(filepath)
end

function main()
    J = 1.0
    Delta = 1.0
    mag = :all
    #mag = 0
    PBC = true

    #do pętli prametry
    L_values = [12]
    h_values = [0.01, 0.1, 1.0, 10.0]
    q_values = [π/2, π]

    #prametry czasowe
    t_min = 0.0
    dt = 0.02

    bin_omega = 0.02 # bin na omegach 

    for L in L_values
        baza_int, baza_bit, indeks_odwrotny = gen_baza_xxz(L; mag=mag)
        H_S = gen_ham_xxz(L, J, Delta, PBC, baza_int, indeks_odwrotny)
        println("Diagonalizacja H_S trwa...")
        diago_HS = eigen(Symmetric(H_S))
        energie_HS = diago_HS.values
        wektory_HS = diago_HS.vectors

        Sz_diag = gen_Sz_diag(L, baza_int)

        t_max = 3.0 * L # tak jak w isntrukcji
        nt = round(Int, (t_max - t_min) / dt) + 1
        t_values = collect(range(t_min, t_max, length=nt))

        #Binowanie w osi omegi tak jak w porejkcie 4 
        omega_max = maximum(energie_HS) - minimum(energie_HS)
        N_bin = floor(Int, omega_max / bin_omega)
        omega_values = collect(-N_bin:N_bin) .* bin_omega

        #Petla po q
        for q in q_values
            println("q = ", q)
            for h in h_values
                println("h = ", h)

                perturbacja_diag = gen_perturbacja(L, q, h, Sz_diag)
                H_P = gen_ham_perturbowany(H_S, perturbacja_diag)
                println("Diagonalizacja H_P trwa...")
                diago_HP = eigen(Symmetric(H_P))
                energie_HP = diago_HP.values
                wektory_HP = diago_HP.vectors

                #Stan podstawowy
                E0_HP = energie_HP[1]
                psi0 = ComplexF64.(wektory_HP[:, 1])

                psi0_HS = wektory_HS' * psi0 # stan początkowy w bazie energi własnych Hs - hamiltonianu bez zaburzenia

                wyniki_Sz = zeros(Float64, nt, L + 1) # Czas + lokalne wartości oczekiwane Sz
                wyniki_qt = zeros(Float64, nt, 4) # Czas + transformata przestrzenna S_q(t)

                S_q_t = zeros(ComplexF64, nt)

                #Ewolucja czasowa
                for (k, t) in enumerate(t_values)
                    psi0_HS_t = psi0_HS .* exp.(-1im .* energie_HS .* t) # ewolucja stanu poczatkowego w bazie energi wałsnych HS

                    psi_t = wektory_HS * psi0_HS_t # powrót do bazy enrgi wałsnych HP

                    Sz_t = Sz_diag * abs2.(psi_t) # ewolucja Sz na całym ukąłdzie jak w porejkdzie 3

                    # Zapis lokalnych magnetyzacji
                    wyniki_Sz[k, 1] = t
                    wyniki_Sz[k, 2:end] = Sz_t

                    # Magnetyzancja w przestrzeni pędów
                    for site in 1:L
                        S_q_t[k] += exp(1im * q * site) * Sz_t[site]
                    end
                    wyniki_qt[k, 1] = t
                    wyniki_qt[k, 2] = real(S_q_t[k])
                    wyniki_qt[k, 3] = imag(S_q_t[k])
                    wyniki_qt[k, 4] = abs(S_q_t[k])
                end
                q_nazwa = string(q)
                #ZAPIS EWOLUCJA CZASOWEJ
                save_data(wyniki_Sz, "Sz_quench_L$(L)_Delta$(Delta)_J$(J)_h$(h)_q$(q_nazwa)_mag$(mag)_PBC$(PBC)")
                #ZAPIS MAGNETYZACJI W PRZESTRZENI PĘDÓw
                save_data(wyniki_qt, "Sq_t_L$(L)_Delta$(Delta)_J$(J)_h$(h)_q$(q_nazwa)_mag$(mag)_PBC$(PBC)")

                ####################################################################################################

                # TRANSFORMATA FOURIERA 
                S_q_omega = zeros(ComplexF64, length(omega_values))
                for (i_omega, omega) in enumerate(omega_values)
                    suma = 0.0 + 0.0im
                    for k in 1:nt
                        #liczenie całki dla jednego omega
                        suma += exp(1im * omega * t_values[k]) * S_q_t[k]
                    end
                    S_q_omega[i_omega] = dt * suma
                end

                wyniki_fourier = zeros(Float64, length(omega_values), 4)
                for i_omega in eachindex(omega_values)
                    wyniki_fourier[i_omega, 1] = omega_values[i_omega]
                    wyniki_fourier[i_omega, 2] = real(S_q_omega[i_omega])
                    wyniki_fourier[i_omega, 3] = imag(S_q_omega[i_omega])
                    wyniki_fourier[i_omega, 4] = abs(S_q_omega[i_omega])
                end
                # ZAPIS TRANSFORMATY FOURIERA
                save_data(wyniki_fourier, "Sq_omega_L$(L)_Delta$(Delta)_J$(J)_h$(h)_q$(q_nazwa)_mag$(mag)_PBC$(PBC)")
            end
        end
    end
end

main()